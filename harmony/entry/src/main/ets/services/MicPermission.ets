import abilityAccessCtrl from '@ohos.abilityAccessCtrl';
import common from '@ohos.app.ability.common';
import { BusinessError } from '@ohos.base';

export async function requestMicrophonePermission(context: common.Context): Promise<boolean> {
  try {
    const atManager: abilityAccessCtrl.AtManager = abilityAccessCtrl.createAtManager();
    const result = await atManager.requestPermissionsFromUser(context, ['ohos.permission.MICROPHONE']);
    return result.authResults.some((status: number) => status === 0);
  } catch (error) {
    const bizError = error as BusinessError;
    console.error('[zhimiao][permission] code=' + bizError.code + ' msg=' + bizError.message);
    return false;
  }
}
