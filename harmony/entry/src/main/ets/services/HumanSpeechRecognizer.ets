import audio from '@ohos.multimedia.audio';
import common from '@ohos.app.ability.common';
import { speechRecognizer } from '@kit.CoreSpeechKit';
import { BusinessError } from '@ohos.base';
import { requestMicrophonePermission } from './MicPermission';

export interface HumanSpeechListener {
  onPartialText: (text: string) => void;
  onFinalText: (text: string) => void;
  onRecognitionError: (message: string) => void;
  onListeningChange: (listening: boolean) => void;
}

const ASR_CHUNK_BYTES: number = 640;
const ASR_SAMPLE_RATE: number = 16000;

export class HumanSpeechRecognizer {
  private engine: speechRecognizer.SpeechRecognitionEngine | null = null;
  private engineUnavailable: boolean = false;
  private capturer: audio.AudioCapturer | null = null;
  private sessionId: string = '';
  private sessionActive: boolean = false;
  private pendingBytes: Uint8Array = new Uint8Array(0);
  private finalText: string = '';
  private partialText: string = '';
  private listener: HumanSpeechListener | null = null;
  private sessionCounter: number = 0;
  private finishTimer: number = -1;

  private buildListener(): speechRecognizer.RecognitionListener {
    const listener: speechRecognizer.RecognitionListener = {
      onStart: (sessionId: string, eventMessage: string) => {
        console.info('[zhimiao][asr] start ' + sessionId + ' ' + eventMessage);
      },
      onEvent: (sessionId: string, eventCode: number, eventMessage: string) => {
        console.info('[zhimiao][asr] event ' + sessionId + ' ' + eventCode + ' ' + eventMessage);
      },
      onResult: (sessionId: string, result: speechRecognizer.SpeechRecognitionResult) => {
        if (sessionId !== this.sessionId) {
          return;
        }
        if (result.result.length === 0) {
          return;
        }
        if (result.isFinal) {
          this.finalText = result.result;
        } else {
          this.partialText = result.result;
          const current: HumanSpeechListener | null = this.listener;
          if (current !== null) {
            current.onPartialText(result.result);
          }
        }
      },
      onComplete: (sessionId: string, eventMessage: string) => {
        if (sessionId !== this.sessionId) {
          return;
        }
        console.info('[zhimiao][asr] complete ' + sessionId + ' ' + eventMessage);
        this.completeSession();
      },
      onError: (sessionId: string, errorCode: number, errorMessage: string) => {
        if (sessionId !== this.sessionId) {
          return;
        }
        console.error('[zhimiao][asr] error ' + sessionId + ' code=' + errorCode + ' msg=' +
          errorMessage);
        this.failSession('语音识别出错（' + errorCode + '）');
      }
    };
    return listener;
  }

  private async ensureEngine(): Promise<speechRecognizer.SpeechRecognitionEngine | null> {
    if (this.engine !== null) {
      return this.engine;
    }
    if (this.engineUnavailable) {
      return null;
    }
    try {
      const extra: Record<string, Object> = { 'locate': 'CN', 'recognizerMode': 'short' };
      const params: speechRecognizer.CreateEngineParams = {
        language: 'zh-CN',
        online: 1,
        extraParams: extra
      };
      const engine: speechRecognizer.SpeechRecognitionEngine =
        await speechRecognizer.createEngine(params);
      engine.setListener(this.buildListener());
      this.engine = engine;
      return engine;
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][asr] create failed code=' + bizError.code + ' msg=' +
        bizError.message);
      this.engineUnavailable = true;
      return null;
    }
  }

  async start(listener: HumanSpeechListener, context: common.Context): Promise<boolean> {
    if (this.sessionActive) {
      return false;
    }
    this.listener = listener;
    const granted: boolean = await requestMicrophonePermission(context);
    if (!granted) {
      listener.onRecognitionError('未获得麦克风权限，请在系统设置中允许');
      return false;
    }
    const engine: speechRecognizer.SpeechRecognitionEngine | null = await this.ensureEngine();
    if (engine === null) {
      listener.onRecognitionError('本机语音识别不可用（模拟器不支持），请改用文字输入');
      return false;
    }
    this.sessionCounter += 1;
    this.sessionId = 'zhimiao' + Date.now() + 's' + this.sessionCounter;
    this.finalText = '';
    this.partialText = '';
    this.pendingBytes = new Uint8Array(0);
    try {
      const audioInfo: speechRecognizer.AudioInfo = {
        audioType: 'pcm',
        sampleRate: ASR_SAMPLE_RATE,
        soundChannel: 1,
        sampleBit: 16
      };
      const extra: Record<string, Object> = {
        'recognitionMode': 0,
        'vadBegin': 3000,
        'vadEnd': 2000,
        'maxAudioDuration': 20000
      };
      const startParams: speechRecognizer.StartParams = {
        sessionId: this.sessionId,
        audioInfo: audioInfo,
        extraParams: extra
      };
      engine.startListening(startParams);
      this.sessionActive = true;

      const streamInfo: audio.AudioStreamInfo = {
        samplingRate: audio.AudioSamplingRate.SAMPLE_RATE_16000,
        channels: audio.AudioChannel.CHANNEL_1,
        sampleFormat: audio.AudioSampleFormat.SAMPLE_FORMAT_S16LE,
        encodingType: audio.AudioEncodingType.ENCODING_TYPE_RAW
      };
      const capturerInfo: audio.AudioCapturerInfo = {
        source: audio.SourceType.SOURCE_TYPE_MIC,
        capturerFlags: 0
      };
      const options: audio.AudioCapturerOptions = {
        streamInfo: streamInfo,
        capturerInfo: capturerInfo
      };
      const capturer: audio.AudioCapturer = await audio.createAudioCapturer(options);
      if (!this.sessionActive) {
        await capturer.release();
        return false;
      }
      this.capturer = capturer;
      capturer.on('readData', (buffer: ArrayBuffer) => {
        this.handleCapturedBytes(new Uint8Array(buffer));
      });
      await capturer.start();
      listener.onListeningChange(true);
      return true;
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][asr] start failed code=' + bizError.code + ' msg=' +
        bizError.message);
      this.sessionActive = false;
      this.stopCapture();
      try {
        engine.cancel(this.sessionId);
      } catch (cancelError) {
        const cancelBizError = cancelError as BusinessError;
        console.error('[zhimiao][asr] cancel failed code=' + cancelBizError.code + ' msg=' +
          cancelBizError.message);
      }
      listener.onRecognitionError('开始说话失败：' + bizError.message);
      return false;
    }
  }

  private handleCapturedBytes(bytes: Uint8Array): void {
    if (!this.sessionActive || this.engine === null) {
      return;
    }
    const combined: Uint8Array = new Uint8Array(this.pendingBytes.length + bytes.length);
    combined.set(this.pendingBytes, 0);
    combined.set(bytes, this.pendingBytes.length);
    let offset: number = 0;
    while (combined.length - offset >= ASR_CHUNK_BYTES) {
      const chunk: Uint8Array = combined.slice(offset, offset + ASR_CHUNK_BYTES);
      try {
        this.engine.writeAudio(this.sessionId, chunk);
      } catch (error) {
        const bizError = error as BusinessError;
        console.error('[zhimiao][asr] writeAudio failed code=' + bizError.code + ' msg=' +
          bizError.message);
        break;
      }
      offset += ASR_CHUNK_BYTES;
    }
    this.pendingBytes = combined.slice(offset);
  }

  async stop(): Promise<void> {
    if (!this.sessionActive) {
      return;
    }
    this.stopCapture();
    const engine: speechRecognizer.SpeechRecognitionEngine | null = this.engine;
    if (engine === null) {
      this.failSession('语音识别引擎不可用');
      return;
    }
    try {
      if (this.pendingBytes.length > 0) {
        const padded: Uint8Array = new Uint8Array(ASR_CHUNK_BYTES);
        padded.set(this.pendingBytes, 0);
        engine.writeAudio(this.sessionId, padded);
        this.pendingBytes = new Uint8Array(0);
      }
      engine.finish(this.sessionId);
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][asr] finish failed code=' + bizError.code + ' msg=' +
        bizError.message);
      this.failSession('结束识别失败');
      return;
    }
    this.finishTimer = setTimeout(() => {
      this.finishTimer = -1;
      if (this.sessionActive) {
        this.completeSession();
      }
    }, 4000);
  }

  private completeSession(): void {
    if (!this.sessionActive) {
      return;
    }
    this.sessionActive = false;
    this.clearFinishTimer();
    this.stopCapture();
    this.pendingBytes = new Uint8Array(0);
    const listener: HumanSpeechListener | null = this.listener;
    this.listener = null;
    if (listener === null) {
      return;
    }
    listener.onListeningChange(false);
    const text: string = this.finalText.length > 0 ? this.finalText : this.partialText;
    if (text.length > 0) {
      listener.onFinalText(text);
    } else {
      listener.onRecognitionError('没听清，再说一次试试');
    }
  }

  private failSession(message: string): void {
    this.sessionActive = false;
    this.clearFinishTimer();
    this.stopCapture();
    this.pendingBytes = new Uint8Array(0);
    const listener: HumanSpeechListener | null = this.listener;
    this.listener = null;
    if (listener !== null) {
      listener.onListeningChange(false);
      listener.onRecognitionError(message);
    }
  }

  private clearFinishTimer(): void {
    if (this.finishTimer >= 0) {
      clearTimeout(this.finishTimer);
      this.finishTimer = -1;
    }
  }

  private async stopCapture(): Promise<void> {
    const capturer: audio.AudioCapturer | null = this.capturer;
    this.capturer = null;
    if (capturer === null) {
      return;
    }
    try {
      await capturer.stop();
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][asr] capture stop code=' + bizError.code + ' msg=' +
        bizError.message);
    }
    try {
      await capturer.release();
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][asr] capture release code=' + bizError.code + ' msg=' +
        bizError.message);
    }
  }

  async release(): Promise<void> {
    this.sessionActive = false;
    this.clearFinishTimer();
    this.listener = null;
    await this.stopCapture();
    if (this.engine !== null) {
      try {
        this.engine.shutdown();
      } catch (error) {
        const bizError = error as BusinessError;
        console.error('[zhimiao][asr] shutdown code=' + bizError.code + ' msg=' +
          bizError.message);
      }
      this.engine = null;
    }
  }
}
