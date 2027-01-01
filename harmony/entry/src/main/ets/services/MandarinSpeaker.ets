import { textToSpeech } from '@kit.CoreSpeechKit';
import { BusinessError } from '@ohos.base';

export class MandarinSpeaker {
  private engine: textToSpeech.TextToSpeechEngine | null = null;
  private engineUnavailable: boolean = false;
  private requestCounter: number = 0;

  private async ensureEngine(): Promise<textToSpeech.TextToSpeechEngine | null> {
    if (this.engine !== null) {
      return this.engine;
    }
    if (this.engineUnavailable) {
      return null;
    }
    try {
      const extra: Record<string, Object> = {
        'style': 'interaction-broadcast',
        'locate': 'CN'
      };
      const params: textToSpeech.CreateEngineParams = {
        language: 'zh-CN',
        person: 13,
        online: 1,
        extraParams: extra
      };
      const engine: textToSpeech.TextToSpeechEngine = await textToSpeech.createEngine(params);
      const listener: textToSpeech.SpeakListener = {
        onStart: (requestId: string, response: textToSpeech.StartResponse) => {
          console.info('[zhimiao][tts] start ' + requestId);
        },
        onComplete: (requestId: string, response: textToSpeech.CompleteResponse) => {
          console.info('[zhimiao][tts] complete ' + requestId);
        },
        onStop: (requestId: string, response: textToSpeech.StopResponse) => {
          console.info('[zhimiao][tts] stop ' + requestId);
        },
        onError: (requestId: string, errorCode: number, errorMessage: string) => {
          console.error('[zhimiao][tts] error ' + requestId + ' code=' + errorCode + ' msg=' +
            errorMessage);
        }
      };
      engine.setListener(listener);
      this.engine = engine;
      return engine;
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][tts] create failed code=' + bizError.code + ' msg=' +
        bizError.message);
      this.engineUnavailable = true;
      return null;
    }
  }

  async speak(text: string): Promise<boolean> {
    if (text.length === 0) {
      return false;
    }
    const engine: textToSpeech.TextToSpeechEngine | null = await this.ensureEngine();
    if (engine === null) {
      return false;
    }
    try {
      this.requestCounter += 1;
      const extra: Record<string, Object> = {
        'queueMode': 1,
        'speed': 1,
        'volume': 2,
        'pitch': 1,
        'languageContext': 'zh-CN',
        'audioType': 'pcm',
        'soundChannel': 1,
        'sampleRate': 24000,
        'playType': 1
      };
      const speakParams: textToSpeech.SpeakParams = {
        requestId: 'zhimiao' + Date.now() + 'r' + this.requestCounter,
        extraParams: extra
      };
      engine.speak(text, speakParams);
      return true;
    } catch (error) {
      const bizError = error as BusinessError;
      console.error('[zhimiao][tts] speak failed code=' + bizError.code + ' msg=' +
        bizError.message);
      return false;
    }
  }

  stop(): void {
    if (this.engine !== null) {
      try {
        this.engine.stop();
      } catch (error) {
        const bizError = error as BusinessError;
        console.error('[zhimiao][tts] stop failed code=' + bizError.code + ' msg=' +
          bizError.message);
      }
    }
  }
}
