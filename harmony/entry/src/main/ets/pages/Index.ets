// 知喵鸿蒙端主页面：聊天式人猫语音对话
//   猫 → 人：按住录猫叫（AudioCapturer）→ 原生分析（libzhimiao.so）→ 普通话翻译 + 朗读
//   人 → 猫：按住说话（CoreSpeechKit 离线语音识别）或打字 → 猫语映射 → 合成猫叫并播放
import audio from '@ohos.multimedia.audio';
import { BusinessError } from '@ohos.base';
import zhimiao from 'libzhimiao.so';
import {
  CatTranslation,
  CatVoiceFeatures,
  DialogueEntry,
  translateCatToMandarin,
  translateHumanToCat
} from '../services/CatTranslateService';
import { MeowVoiceSpec } from '../services/MeowSynth';
import { MeowAudioPlayer } from '../services/MeowAudioPlayer';
import { MandarinSpeaker } from '../services/MandarinSpeaker';
import { HumanSpeechListener, HumanSpeechRecognizer } from '../services/HumanSpeechRecognizer';
import { requestMicrophonePermission } from '../services/MicPermission';

// 与 C++ 端 ZmAnalysisResult（api.h）对应的 JS 对象结构
interface AnalysisResult {
  probs: number[];          // [B 撒娇, F 讨食, I 孤独]
  topClass: number;         // 0/1/2
  confidence: number;       // 0~1
  pitchHz: number;
  rawDurationSec: number;
  cleanDurationSec: number;
  rmsEnergy: number;
  peakPos: number;
  waveformBars: number[];   // 24 个归一化波形条
}

@Entry
@Component
struct Index {
  // ---- 引擎与对话状态 ----
  @State engineReady: boolean = false;
  @State engineError: string = '';
  @State statusText: string = '按住下方按钮说话，松手即翻译';
  @State dialogueMode: string = 'cat'; // 'cat' 猫→人 | 'human' 人→猫
  @State dialogueEntries: DialogueEntry[] = [];
  @State ttsAvailable: boolean = true;

  // ---- 猫叫录音状态 ----
  @State isRecording: boolean = false;
  @State elapsedSeconds: number = 0;
  @State recordedSamples: number = 0;
  @State waveformBars: number[] = new Array<number>(24).fill(0.12);

  // ---- 人声识别状态 ----
  @State isListeningHuman: boolean = false;
  @State partialHumanText: string = '';
  @State humanDraft: string = '';

  private audioCapturer: audio.AudioCapturer | null = null;
  private recordedChunks: Int16Array[] = [];
  private totalSamples: number = 0;
  private countUpTimer: number = -1;
  private nativeHandle: ESObject = null;
  private entryCounter: number = 0;
  private catHoldActive: boolean = false;
  private catStarting: boolean = false;
  private humanHoldActive: boolean = false;
  private humanStarting: boolean = false;
  private listScroller: Scroller = new Scroller();
  private meowPlayer: MeowAudioPlayer = new MeowAudioPlayer();
  private mandarinSpeaker: MandarinSpeaker = new MandarinSpeaker();
  private humanRecognizer: HumanSpeechRecognizer = new HumanSpeechRecognizer();

  aboutToAppear(): void {
    this.initializeEngine();
  }

  aboutToDisappear(): void {
    if (this.countUpTimer >= 0) {
      clearInterval(this.countUpTimer);
      this.countUpTimer = -1;
    }
    this.catHoldActive = false;
    this.humanHoldActive = false;
    this.meowPlayer.stop();
    this.mandarinSpeaker.stop();
    this.humanRecognizer.release();
    const capturer: audio.AudioCapturer | null = this.audioCapturer;
    this.audioCapturer = null;
    if (capturer !== null) {
      capturer.stop().then(() => capturer.release()).catch((error: BusinessError) => {
        hilogError('aboutToDisappear', error);
      });
    }
  }

  // 从 rawfile 读取模型 JSON 字节并创建原生引擎（external 句柄由 GC 自动释放）
  private initializeEngine(): void {
    try {
      const context = getContext(this);
      const modelBytes: Uint8Array = context.resourceManager.getRawFileContentSync('cat_ai_model.json');
      this.nativeHandle = zhimiao.createEngine(modelBytes);
      this.engineReady = this.nativeHandle !== null && this.nativeHandle !== undefined;
      this.engineError = this.engineReady ? '' : '模型加载失败';
      if (this.engineReady) {
        this.statusText = '按住下方按钮说话，松手即翻译';
      }
    } catch (error) {
      const bizError = error as BusinessError;
      this.engineError = '引擎初始化失败: ' + bizError.message;
      hilogError('initializeEngine', bizError);
    }
  }

  // ---- 模式切换 ----
  private switchMode(nextMode: string): void {
    if (this.dialogueMode === nextMode) {
      return;
    }
    if (this.isRecording || this.isListeningHuman || this.catStarting || this.humanStarting) {
      this.statusText = '请先松开当前录音';
      return;
    }
    this.dialogueMode = nextMode;
    this.statusText = nextMode === 'cat' ? '按住按钮录猫叫，松手转普通话' : '按住按钮说人话，松手转猫语';
  }

  private nextEntryId(): number {
    this.entryCounter += 1;
    return this.entryCounter;
  }

  private appendEntry(entry: DialogueEntry): void {
    this.dialogueEntries = this.dialogueEntries.concat([entry]);
    setTimeout(() => {
      this.listScroller.scrollEdge(Edge.Bottom);
    }, 60);
  }

  // ---- 猫叫按住录音（8k/16bit/单声道） ----
  private onCatTouch(event: TouchEvent): void {
    if (event.type === TouchType.Down) {
      this.beginCatHold();
    } else if (event.type === TouchType.Up || event.type === TouchType.Cancel) {
      this.endCatHold();
    }
  }

  private beginCatHold(): void {
    if (this.catHoldActive || this.catStarting || this.isRecording) {
      return;
    }
    this.catHoldActive = true;
    this.catStarting = true;
    this.startRecording().then((started: boolean) => {
      this.catStarting = false;
      if (!started) {
        this.catHoldActive = false;
        return;
      }
      if (!this.catHoldActive && this.isRecording) {
        this.stopRecording();
      }
    }).catch((error: BusinessError) => {
      this.catStarting = false;
      this.catHoldActive = false;
      hilogError('beginCatHold', error);
    });
  }

  private endCatHold(): void {
    if (!this.catHoldActive) {
      return;
    }
    this.catHoldActive = false;
    if (this.isRecording) {
      this.stopRecording();
    }
  }

  private async startRecording(): Promise<boolean> {
    if (!this.engineReady) {
      this.statusText = '引擎未就绪: ' + this.engineError;
      return false;
    }
    const granted: boolean = await requestMicrophonePermission(getContext(this));
    if (!granted) {
      this.statusText = '未获得麦克风权限，请在设置中允许';
      return false;
    }
    this.recordedChunks = [];
    this.totalSamples = 0;
    this.elapsedSeconds = 0;
    this.recordedSamples = 0;

    try {
      const streamInfo: audio.AudioStreamInfo = {
        samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_8000,
        channels: audio.AudioChannel.CHANNEL_1,
        sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
        encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
      };
      const capturerInfo: audio.AudioCapturerInfo = {
        source: audio.SourceType.SOURCE_TYPE_MIC,
        capturerFlags: 0
      };
      const capturerOptions: audio.AudioCapturerOptions = {
        streamInfo: streamInfo,
        capturerInfo: capturerInfo
      };
      this.audioCapturer = await audio.createAudioCapturer(capturerOptions);
      this.audioCapturer.on('readData', (buffer: ArrayBuffer) => {
        // 每次回调一段 16bit PCM，攒起来等松手后一次性分析
        const chunk = new Int16Array(buffer);
        if (chunk.length > 0) {
          this.recordedChunks.push(chunk);
          this.totalSamples += chunk.length;
          this.recordedSamples = this.totalSamples;
        }
      });
      await this.audioCapturer.start();
    } catch (error) {
      const bizError = error as BusinessError;
      this.statusText = '开始录音失败: ' + bizError.message;
      hilogError('startRecording', bizError);
      this.audioCapturer = null;
      return false;
    }
    this.isRecording = true;
    this.statusText = '正在录猫叫…松开结束';
    this.countUpTimer = setInterval(() => {
      this.elapsedSeconds += 1;
    }, 1000);
    return true;
  }

  private async stopRecording(): Promise<void> {
    if (this.countUpTimer >= 0) {
      clearInterval(this.countUpTimer);
      this.countUpTimer = -1;
    }
    if (this.audioCapturer === null) {
      return;
    }
    this.isRecording = false;
    try {
      await this.audioCapturer.stop();
      await this.audioCapturer.release();
    } catch (error) {
      hilogError('stopRecording', error as BusinessError);
    }
    this.audioCapturer = null;
    this.analyzeRecorded();
  }

  // 合并所有 PCM 分片并调用原生分析
  private analyzeRecorded(): void {
    if (this.totalSamples === 0) {
      this.statusText = '没有录到声音，按住多录一小会儿';
      return;
    }
    const merged = new Int16Array(this.totalSamples);
    let offset = 0;
    for (const chunk of this.recordedChunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.statusText = '分析中…';
    const result = zhimiao.analyzePcm(this.nativeHandle, merged, merged.length, 1, 8000) as AnalysisResult;
    this.applyResult(result, '录音');
  }

  // 演示样本：rawfile 里的 WAV 字节直接进原生分析（无需麦克风）
  private analyzeDemoSample(rawfileName: string, sampleLabel: string): void {
    if (!this.engineReady) {
      this.statusText = '引擎未就绪';
      return;
    }
    try {
      const context = getContext(this);
      const wavBytes: Uint8Array = context.resourceManager.getRawFileContentSync(rawfileName);
      this.statusText = '分析中…';
      const result = zhimiao.analyzeWavBytes(this.nativeHandle, wavBytes) as AnalysisResult;
      this.applyResult(result, sampleLabel);
    } catch (error) {
      const bizError = error as BusinessError;
      this.statusText = '演示样本分析失败: ' + bizError.message;
      hilogError('analyzeDemoSample', bizError);
    }
  }

  // 猫叫分析结果 → 普通话翻译 → 对话记录 + 语音播报
  private applyResult(result: AnalysisResult, sourceName: string): void {
    const label: string = zhimiao.classLabelZh(result.topClass);
    this.waveformBars = result.waveformBars.slice(0, 24);
    const confidencePct: number = Math.round(result.confidence * 100);
    const features: CatVoiceFeatures = {
      topClass: result.topClass,
      confidence: result.confidence,
      pitchHz: result.pitchHz,
      rawDurationSec: result.rawDurationSec
    };
    const mandarin: string = translateCatToMandarin(features);
    const entry: DialogueEntry = {
      entryId: this.nextEntryId(),
      speaker: 'cat',
      sourceText: '喵～（' + sourceName + '）',
      translation: mandarin,
      hint: label + ' · 置信度 ' + confidencePct + '% · 基频 ' + Math.round(result.pitchHz) +
        ' Hz · 时长 ' + (Math.round(result.rawDurationSec * 100) / 100) + 's',
      probs: [result.probs[0], result.probs[1], result.probs[2]],
      voice: null,
      speakText: mandarin
    };
    this.appendEntry(entry);
    this.statusText = sourceName + ' 翻译完成 · 置信度 ' + confidencePct + '%';
    this.speakMandarin(mandarin);
  }

  // ---- 人 → 猫 ----
  private submitHumanText(text: string): void {
    const content: string = text.trim();
    if (content.length === 0) {
      this.statusText = '还没有听到或输入内容';
      return;
    }
    const translation: CatTranslation = translateHumanToCat(content);
    const entry: DialogueEntry = {
      entryId: this.nextEntryId(),
      speaker: 'human',
      sourceText: content,
      translation: translation.catText,
      hint: translation.catMeaning,
      probs: [],
      voice: translation.voice,
      speakText: ''
    };
    this.appendEntry(entry);
    this.humanDraft = '';
    this.statusText = '已翻译成猫语，正在播放猫叫…';
    this.meowPlayer.playVoice(translation.voice).then((played: boolean) => {
      if (played) {
        this.statusText = '猫语已播放 · 点“再听猫叫”可重听';
      }
    }).catch((error: BusinessError) => {
      this.statusText = '猫叫播放失败: ' + error.message;
      hilogError('playVoice', error);
    });
  }

  private onHumanTouch(event: TouchEvent): void {
    if (event.type === TouchType.Down) {
      this.beginHumanHold();
    } else if (event.type === TouchType.Up || event.type === TouchType.Cancel) {
      this.endHumanHold();
    }
  }

  private beginHumanHold(): void {
    if (this.humanHoldActive || this.humanStarting || this.isListeningHuman) {
      return;
    }
    this.humanHoldActive = true;
    this.humanStarting = true;
    this.partialHumanText = '';
    this.startHumanListening().then((started: boolean) => {
      this.humanStarting = false;
      if (!started) {
        this.humanHoldActive = false;
        return;
      }
      if (!this.humanHoldActive && this.isListeningHuman) {
        this.stopHumanListening();
      }
    }).catch((error: BusinessError) => {
      this.humanStarting = false;
      this.humanHoldActive = false;
      hilogError('beginHumanHold', error);
    });
  }

  private endHumanHold(): void {
    if (!this.humanHoldActive) {
      return;
    }
    this.humanHoldActive = false;
    if (this.isListeningHuman) {
      this.stopHumanListening();
    }
  }

  private startHumanListening(): Promise<boolean> {
    this.partialHumanText = '';
    this.statusText = '正在听你说…松开结束';
    const listener: HumanSpeechListener = {
      onPartialText: (text: string) => {
        this.partialHumanText = text;
      },
      onFinalText: (text: string) => {
        this.isListeningHuman = false;
        this.partialHumanText = '';
        this.submitHumanText(text);
      },
      onRecognitionError: (message: string) => {
        this.isListeningHuman = false;
        this.partialHumanText = '';
        this.statusText = message;
      },
      onListeningChange: (listening: boolean) => {
        this.isListeningHuman = listening;
        if (listening) {
          this.statusText = '正在听你说…松开结束';
        }
      }
    };
    return this.humanRecognizer.start(listener, getContext(this));
  }

  private stopHumanListening(): void {
    if (!this.isListeningHuman) {
      return;
    }
    this.isListeningHuman = false;
    this.statusText = '识别中…';
    this.humanRecognizer.stop();
  }

  // ---- 播放/朗读 ----
  private replayMeow(voice: MeowVoiceSpec | null): void {
    if (voice === null) {
      return;
    }
    this.statusText = '正在播放猫语…';
    this.meowPlayer.playVoice(voice).then((played: boolean) => {
      if (played) {
        this.statusText = '猫语已播放';
      }
    }).catch((error: BusinessError) => {
      this.statusText = '猫叫播放失败: ' + error.message;
      hilogError('replayMeow', error);
    });
  }

  private speakMandarin(text: string): void {
    this.mandarinSpeaker.speak(text).then((started: boolean) => {
      if (!started) {
        this.ttsAvailable = false;
      }
    }).catch((error: BusinessError) => {
      this.ttsAvailable = false;
      hilogError('speakMandarin', error);
    });
  }

  private speakEntry(text: string): void {
    if (text.length === 0) {
      return;
    }
    this.statusText = '正在朗读普通话…';
    this.mandarinSpeaker.speak(text).then((started: boolean) => {
      if (!started) {
        this.ttsAvailable = false;
        this.statusText = '本机暂不支持语音播报，可查看文字翻译';
      }
    }).catch((error: BusinessError) => {
      this.ttsAvailable = false;
      hilogError('speakEntry', error);
    });
  }

  @Builder
  DialogueBubble(entry: DialogueEntry) {
    if (entry.speaker === 'human') {
      Row() {
        Column({ space: 5 }) {
          Text('我 · 普通话')
            .fontSize(11)
            .fontColor('#7a8a7e')
          Text(entry.sourceText)
            .fontSize(14)
            .fontColor('#333333')
          Text('猫语：' + entry.translation)
            .fontSize(20)
            .fontWeight(FontWeight.Bold)
            .fontColor('#4a7c59')
          Text(entry.hint)
            .fontSize(11)
            .fontColor('#888888')
          Button('再听猫叫')
            .height(30)
            .fontSize(12)
            .backgroundColor('#4a7c59')
            .onClick(() => this.replayMeow(entry.voice))
        }
        .alignItems(HorizontalAlign.Start)
        .padding(12)
        .borderRadius(14)
        .backgroundColor('#e9f1ea')
        .constraintSize({ maxWidth: '86%' })
      }
      .width('100%')
      .justifyContent(FlexAlign.End)
    } else {
      Row() {
        Column({ space: 5 }) {
          Text('猫 · 普通话翻译')
            .fontSize(11)
            .fontColor('#9a7b4f')
          Text(entry.sourceText)
            .fontSize(12)
            .fontColor('#9a7b4f')
          Text(entry.translation)
            .fontSize(17)
            .fontWeight(FontWeight.Bold)
            .fontColor('#8a5a1c')
          Text(entry.hint)
            .fontSize(11)
            .fontColor('#888888')
          if (entry.probs.length === 3) {
            ForEach([0, 1, 2], (classIndex: number) => {
              Row({ space: 6 }) {
                Text(['撒娇抚摸', '讨食', '孤独不安'][classIndex])
                  .fontSize(10)
                  .fontColor('#666666')
                  .width(52)
                Stack({ alignContent: Alignment.Start }) {
                  Row()
                    .width(110)
                    .height(6)
                    .backgroundColor('#eeeeee')
                    .borderRadius(3)
                  Row()
                    .width(Math.max(3, entry.probs[classIndex] * 110))
                    .height(6)
                    .backgroundColor(['#4a7c59', '#e0a458', '#6c5ce7'][classIndex])
                    .borderRadius(3)
                }
                Text(Math.round(entry.probs[classIndex] * 100) + '%')
                  .fontSize(10)
                  .fontColor('#666666')
                  .width(34)
                  .textAlign(TextAlign.End)
              }
            }, (classIndex: number) => entry.entryId + 'p' + classIndex.toString())
          }
          Button('朗读普通话')
            .height(30)
            .fontSize(12)
            .backgroundColor('#8a5a1c')
            .onClick(() => this.speakEntry(entry.speakText))
        }
        .alignItems(HorizontalAlign.Start)
        .padding(12)
        .borderRadius(14)
        .backgroundColor('#fdf3e3')
        .constraintSize({ maxWidth: '86%' })
      }
      .width('100%')
      .justifyContent(FlexAlign.Start)
    }
  }

  build() {
    Column({ space: 8 }) {
      // ---- 头部 ----
      Row({ space: 10 }) {
        Column({ space: 2 }) {
          Text('知喵 · 人猫对话')
            .fontSize(22)
            .fontWeight(FontWeight.Bold)
          Text('按住说话 · 松手翻译 · 仅供娱乐')
            .fontSize(11)
            .fontColor('#888888')
        }
        .alignItems(HorizontalAlign.Start)
      }
      .width('92%')

      // ---- 模式切换 ----
      Row({ space: 8 }) {
        Button('猫语 → 普通话')
          .layoutWeight(1)
          .height(36)
          .fontSize(13)
          .backgroundColor(this.dialogueMode === 'cat' ? '#4a7c59' : '#e6e4dc')
          .fontColor(this.dialogueMode === 'cat' ? '#ffffff' : '#555555')
          .onClick(() => this.switchMode('cat'))
        Button('普通话 → 猫语')
          .layoutWeight(1)
          .height(36)
          .fontSize(13)
          .backgroundColor(this.dialogueMode === 'human' ? '#4a7c59' : '#e6e4dc')
          .fontColor(this.dialogueMode === 'human' ? '#ffffff' : '#555555')
          .onClick(() => this.switchMode('human'))
      }
      .width('92%')

      // ---- 状态行 ----
      Text(this.statusText)
        .fontSize(12)
        .fontColor('#2e7d32')
        .textAlign(TextAlign.Center)
        .padding({ left: 12, right: 12 })
      if (!this.engineReady && this.engineError.length > 0) {
        Text('引擎错误：' + this.engineError)
          .fontSize(11)
          .fontColor('#c62828')
      }
      if (!this.ttsAvailable) {
        Text('本机语音播报不可用，已显示文字翻译')
          .fontSize(11)
          .fontColor('#999999')
      }

      // ---- 对话记录 ----
      Scroll(this.listScroller) {
        Column({ space: 10 }) {
          if (this.dialogueEntries.length === 0) {
            Column({ space: 8 }) {
              Text('还没有对话')
                .fontSize(14)
                .fontColor('#999999')
              Text('按住下方按钮说话，松手就翻译；也可以点演示样本或打字')
                .fontSize(12)
                .fontColor('#999999')
                .textAlign(TextAlign.Center)
                .padding({ left: 24, right: 24 })
            }
            .width('100%')
            .padding({ top: 32, bottom: 32 })
            .alignItems(HorizontalAlign.Center)
          }
          ForEach(this.dialogueEntries, (entry: DialogueEntry) => {
            this.DialogueBubble(entry)
          }, (entry: DialogueEntry) => entry.entryId.toString())
        }
        .width('100%')
        .padding({ left: 4, right: 4, top: 4, bottom: 8 })
      }
      .layoutWeight(1)
      .width('92%')
      .scrollBar(BarState.Off)

      // ---- 底部操作区 ----
      Column({ space: 8 }) {
        if (this.dialogueMode === 'cat') {
          Row({ space: 2 }) {
            ForEach(this.waveformBars, (bar: number) => {
              Column()
                .width(8)
                .height(bar * 40)
                .backgroundColor('#4a7c59')
                .borderRadius(3)
            }, (bar: number, index: number) => index.toString())
          }
          .height(44)
          .alignItems(VerticalAlign.Bottom)
          .justifyContent(FlexAlign.Center)

          Row({ space: 8 }) {
            Button('讨食喵')
              .layoutWeight(1)
              .height(30)
              .fontSize(12)
              .backgroundColor('#e0a458')
              .onClick(() => this.analyzeDemoSample('demo_food.wav', '讨食喵样本'))
            Button('撒娇喵')
              .layoutWeight(1)
              .height(30)
              .fontSize(12)
              .backgroundColor('#4a7c59')
              .onClick(() => this.analyzeDemoSample('demo_brushing.wav', '撒娇喵样本'))
            Button('孤独喵')
              .layoutWeight(1)
              .height(30)
              .fontSize(12)
              .backgroundColor('#6c5ce7')
              .onClick(() => this.analyzeDemoSample('demo_isolation.wav', '孤独喵样本'))
          }
          .width('100%')

          Button(this.isRecording ? '松开结束 · 正在录猫叫 ' + this.elapsedSeconds + 's' :
            '按住录猫叫 · 松手转普通话')
            .width('100%')
            .height(52)
            .fontSize(16)
            .backgroundColor(this.isRecording ? '#c62828' : '#4a7c59')
            .onTouch((event: TouchEvent) => {
              this.onCatTouch(event);
            })
        }

        if (this.dialogueMode === 'human') {
          if (this.isListeningHuman || this.partialHumanText.length > 0) {
            Text('听到：' + (this.partialHumanText.length > 0 ? this.partialHumanText : '正在听…'))
              .fontSize(12)
              .fontColor('#555555')
              .padding({ left: 12, right: 12 })
          }
          Row({ space: 8 }) {
            TextInput({ text: this.humanDraft, placeholder: '也可打字，如“过来吃饭啦”' })
              .layoutWeight(1)
              .height(38)
              .fontSize(14)
              .backgroundColor('#ffffff')
              .onChange((value: string) => {
                this.humanDraft = value;
              })
            Button('→ 猫语')
              .height(38)
              .fontSize(13)
              .backgroundColor('#8a5a1c')
              .onClick(() => this.submitHumanText(this.humanDraft))
          }
          .width('100%')

          Button(this.isListeningHuman ? '松开结束 · 正在听你说…' :
            '按住说人话 · 松手转猫语')
            .width('100%')
            .height(52)
            .fontSize(16)
            .backgroundColor(this.isListeningHuman ? '#c62828' : '#4a7c59')
            .onTouch((event: TouchEvent) => {
              this.onHumanTouch(event);
            })
        }
      }
      .width('92%')
      .padding({ left: 12, right: 12, top: 10, bottom: 10 })
      .borderRadius(18)
      .backgroundColor('#ffffff')
      .shadow({ radius: 12, color: 'rgba(0,0,0,0.06)', offsetX: 0, offsetY: -2 })
    }
    .width('100%')
    .height('100%')
    .padding({ top: 18, bottom: 14 })
    .backgroundColor('#f5f4ef')
    .alignItems(HorizontalAlign.Center)
  }
}

// hilog 封装（避免页面里到处写 domain/tag）
function hilogError(site: string, error: BusinessError): void {
  console.error('[zhimiao][' + site + '] code=' + error.code + ' msg=' + error.message);
}
