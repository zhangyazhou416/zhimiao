// 知喵鸿蒙端主页面：录音（AudioCapturer）→ 原生分析（libzhimiao.so）→ 结果卡片
// 另附 3 个内置演示样本（rawfile），无需麦克风即可体验。
import audio from '@ohos.multimedia.audio';
import abilityAccessCtrl from '@ohos.abilityAccessCtrl';
import { BusinessError } from '@ohos.base';

// 原生桥接层导出（C++ 编译产物 libzhimiao.so，接口见 bindings/ohos/napi_zhimiao.cpp）
import zhimiao from 'libzhimiao.so';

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

interface RecordChunk {
  data: ArrayBuffer;
}

@Entry
@Component
struct Index {
  // ---- 引擎与录音状态 ----
  @State engineReady: boolean = false;
  @State engineError: string = '';
  @State isRecording: boolean = false;
  @State elapsedSeconds: number = 0;
  @State recordedSamples: number = 0;
  @State statusText: string = '点按录音，或先试试演示样本';
  // ---- 分析结果 ----
  @State hasResult: boolean = false;
  @State resultLabel: string = '';
  @State resultConfidence: number = 0;
  @State resultPitch: number = 0;
  @State resultDuration: number = 0;
  @State probs: number[] = [0, 0, 0];
  @State waveformBars: number[] = new Array<number>(24).fill(0.12);

  private audioCapturer: audio.AudioCapturer | null = null;
  private recordedChunks: Int16Array[] = [];
  private totalSamples: number = 0;
  private timerId: number = -1;
  private nativeHandle: ESObject = null;
  private countUpTimer: number = -1;

  aboutToAppear(): void {
    this.initializeEngine();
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
        this.statusText = '引擎就绪（版本 ' + zhimiao.version() + '）';
      }
    } catch (error) {
      const bizError = error as BusinessError;
      this.engineError = '引擎初始化失败: ' + bizError.message;
      hilogError('initializeEngine', bizError);
    }
  }

  // ---- 麦克风权限 ----
  private async requestMicrophonePermission(): Promise<boolean> {
    try {
      const context = getContext(this);
      const atManager = abilityAccessCtrl.createAtManager();
      const bundleFlags = 0; // 仅申请本应用权限
      const tokenID = await atManager.requestPermissionsFromUser(context,
        ['ohos.permission.MICROPHONE']);
      // grantStatus: 0 已授权 / -1 未决定 / 2 拒绝（此处只看是否有通过项）
      const granted = tokenID.authResults.some((status: number) => status === 0);
      return granted;
    } catch (error) {
      hilogError('requestPermission', error as BusinessError);
      return false;
    }
  }

  // ---- 录音 ----
  private async startRecording(): Promise<void> {
    if (!this.engineReady) {
      this.statusText = '引擎未就绪: ' + this.engineError;
      return;
    }
    const granted = await this.requestMicrophonePermission();
    if (!granted) {
      this.statusText = '未获得麦克风权限，请在设置中允许';
      return;
    }
    this.recordedChunks = [];
    this.totalSamples = 0;
    this.elapsedSeconds = 0;
    this.recordedSamples = 0;

    const streamInfo: audio.AudioStreamInfo = {
      samplingRate: audio.AudioSampleRate.HZ_8000,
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
      // 每次回调一段 16bit PCM，攒起来等停止后一次性分析
      const chunk = new Int16Array(buffer);
      if (chunk.length > 0) {
        this.recordedChunks.push(chunk);
        this.totalSamples += chunk.length;
        this.recordedSamples = this.totalSamples;
      }
    });
    await this.audioCapturer.start();
    this.isRecording = true;
    this.statusText = '录音中… 对猫叫按住手机';
    this.countUpTimer = setInterval(() => {
      this.elapsedSeconds += 1;
    }, 1000);
  }

  private async stopRecording(): Promise<void> {
    if (this.countUpTimer >= 0) {
      clearInterval(this.countUpTimer);
      this.countUpTimer = -1;
    }
    if (this.audioCapturer === null) return;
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
      this.statusText = '没有录到声音';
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
    this.applyResult(result, '录音分析');
  }

  // 演示样本：rawfile 里的 WAV 字节直接进原生分析（无需麦克风）
  private analyzeDemoSample(rawfileName: string): void {
    if (!this.engineReady) {
      this.statusText = '引擎未就绪';
      return;
    }
    try {
      const context = getContext(this);
      const wavBytes: Uint8Array = context.resourceManager.getRawFileContentSync(rawfileName);
      this.statusText = '分析中…';
      const result = zhimiao.analyzeWavBytes(this.nativeHandle, wavBytes) as AnalysisResult;
      this.applyResult(result, '演示样本');
    } catch (error) {
      const bizError = error as BusinessError;
      this.statusText = '演示样本分析失败: ' + bizError.message;
      hilogError('analyzeDemoSample', bizError);
    }
  }

  private applyResult(result: AnalysisResult, sourceName: string): void {
    this.hasResult = true;
    this.resultLabel = zhimiao.classLabelZh(result.topClass);
    this.resultConfidence = result.confidence;
    this.resultPitch = result.pitchHz;
    this.resultDuration = result.rawDurationSec;
    this.probs = [result.probs[0], result.probs[1], result.probs[2]];
    this.waveformBars = result.waveformBars.slice(0, 24);
    const roundedConfidence = Math.round(result.confidence * 1000) / 10;
    this.statusText = sourceName + ' 完成 · 置信度 ' + roundedConfidence + '%';
  }

  build() {
    Column({ space: 14 }) {
      Text('知喵')
        .fontSize(30)
        .fontWeight(FontWeight.Bold)
      Text('声学特征推断 · 仅供娱乐参考')
        .fontSize(12)
        .fontColor('#888888')

      // ---- 状态行 ----
      Text(this.engineReady ? this.statusText : ('引擎错误: ' + this.engineError))
        .fontSize(14)
        .fontColor(this.engineReady ? '#2e7d32' : '#c62828')

      // ---- 波形条 ----
      Row({ space: 2 }) {
        ForEach(this.waveformBars, (bar: number) => {
          Column()
            .width(10)
            .height(bar * 80)
            .backgroundColor('#4a7c59')
            .borderRadius(3)
        }, (bar: number, index: number) => index.toString())
      }
      .height(84)
      .alignItems(VerticalAlign.Bottom)
      .justifyContent(FlexAlign.Center)

      // ---- 录音按钮 ----
      Button(this.isRecording ? '停止录音 (' + this.elapsedSeconds + 's · ' +
        this.recordedSamples + ' 采样)' : '录音识别')
        .width(220)
        .height(48)
        .fontSize(16)
        .backgroundColor(this.isRecording ? '#c62828' : '#4a7c59')
        .onClick(() => {
          if (this.isRecording) {
            this.stopRecording();
          } else {
            this.startRecording();
          }
        })

      // ---- 结果卡片 ----
      if (this.hasResult) {
        Column({ space: 10 }) {
          Text('它的意思是')
            .fontSize(13)
            .fontColor('#888888')
          Text(this.resultLabel)
            .fontSize(28)
            .fontWeight(FontWeight.Bold)
            .fontColor('#4a7c59')
          Text('置信度 ' + Math.round(this.resultConfidence * 100) + '% · 基频 ' +
            Math.round(this.resultPitch) + ' Hz · 时长 ' +
            (Math.round(this.resultDuration * 100) / 100) + 's')
            .fontSize(13)
            .fontColor('#555555')
          // 三类概率条
          ForEach([0, 1, 2], (classIndex: number) => {
            Row({ space: 8 }) {
              Text(['撒娇抚摸', '讨食', '孤独不安'][classIndex])
                .fontSize(12)
                .width(60)
              Stack({ alignContent: AlignStart }) {
                Row()
                  .width(220)
                  .height(10)
                  .backgroundColor('#eeeeee')
                  .borderRadius(5)
                Row()
                  .width(Math.max(4, this.probs[classIndex] * 220))
                  .height(10)
                  .backgroundColor(['#4a7c59', '#e0a458', '#6c5ce7'][classIndex])
                  .borderRadius(5)
              }
              Text(Math.round(this.probs[classIndex] * 100) + '%')
                .fontSize(12)
                .width(40)
                .textAlign(TextAlign.End)
            }
          }, (classIndex: number) => classIndex.toString())
          Text('以上为声学特征推断结果，非真实"猫语翻译"')
            .fontSize(11)
            .fontColor('#999999')
        }
        .width('92%')
        .padding(16)
        .borderRadius(16)
        .backgroundColor('#ffffff')
        .shadow({ radius: 12, color: 'rgba(0,0,0,0.08)', offsetX: 0, offsetY: 4 })
      }

      // ---- 演示样本 ----
      Text('演示样本（无需麦克风）')
        .fontSize(13)
        .fontColor('#888888')
      Row({ space: 10 }) {
        Button('讨食喵')
          .backgroundColor('#e0a458')
          .onClick(() => this.analyzeDemoSample('demo_food.wav'))
        Button('撒娇喵')
          .backgroundColor('#4a7c59')
          .onClick(() => this.analyzeDemoSample('demo_brushing.wav'))
        Button('孤独喵')
          .backgroundColor('#6c5ce7')
          .onClick(() => this.analyzeDemoSample('demo_isolation.wav'))
      }
    }
    .width('100%')
    .height('100%')
    .padding({ top: 30, bottom: 30 })
    .backgroundColor('#f5f4ef')
    .alignItems(HorizontalAlign.Center)
  }
}

// hilog 封装（避免页面里到处写 domain/tag）
function hilogError(site: string, error: BusinessError): void {
  console.error('[zhimiao][' + site + '] code=' + error.code + ' msg=' + error.message);
}
