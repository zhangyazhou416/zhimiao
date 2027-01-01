import { MeowVoiceSpec } from './MeowSynth';

export interface HumanIntentRule {
  intentKey: string;
  keywords: string[];
  catText: string;
  catMeaning: string;
  basePitchHz: number;
  syllableCount: number;
  syllableDurationSec: number;
  gapSec: number;
  hissy: boolean;
}

export interface CatTranslation {
  intentKey: string;
  humanText: string;
  catText: string;
  catMeaning: string;
  voice: MeowVoiceSpec;
}

export interface CatVoiceFeatures {
  topClass: number;
  confidence: number;
  pitchHz: number;
  rawDurationSec: number;
}

export interface DialogueEntry {
  entryId: number;
  speaker: string;
  sourceText: string;
  translation: string;
  hint: string;
  probs: number[];
  voice: MeowVoiceSpec | null;
  speakText: string;
}

const HUMAN_INTENT_RULES: HumanIntentRule[] = [
  {
    intentKey: 'feed',
    keywords: ['吃', '饭', '饿', '零食', '罐头', '小鱼干', '猫粮', '喵粮', '肉', '喂'],
    catText: '喵呜～喵！喵呜～',
    catMeaning: '（猫语：有好吃的！快给我！）',
    basePitchHz: 480,
    syllableCount: 3,
    syllableDurationSec: 0.28,
    gapSec: 0.1,
    hissy: false
  },
  {
    intentKey: 'love',
    keywords: ['摸', '抱', '亲', '乖', '可爱', '喜欢', '爱', '陪', '蹭', '舒服', '宝贝'],
    catText: '喵～呜喵～',
    catMeaning: '（猫语：好舒服呀，我喜欢你，再多摸摸我）',
    basePitchHz: 420,
    syllableCount: 3,
    syllableDurationSec: 0.32,
    gapSec: 0.12,
    hissy: false
  },
  {
    intentKey: 'play',
    keywords: ['玩', '球', '逗', '猫棒', '出去', '跑', '抓', '扑'],
    catText: '喵喵！喵喵喵～',
    catMeaning: '（猫语：陪我玩！那个会动的东西在哪儿？）',
    basePitchHz: 520,
    syllableCount: 4,
    syllableDurationSec: 0.2,
    gapSec: 0.08,
    hissy: false
  },
  {
    intentKey: 'call',
    keywords: ['过来', '来', '名字', '宝宝', '咪咪', '叫你', '在哪', '这里'],
    catText: '喵？喵喵！',
    catMeaning: '（猫语：你在叫我吗？我在这儿呢）',
    basePitchHz: 460,
    syllableCount: 2,
    syllableDurationSec: 0.26,
    gapSec: 0.14,
    hissy: false
  },
  {
    intentKey: 'sleep',
    keywords: ['睡', '晚安', '休息', '累', '安静', '别吵', '困'],
    catText: '喵～…喵…',
    catMeaning: '（猫语：困了，我要去睡一会儿）',
    basePitchHz: 360,
    syllableCount: 2,
    syllableDurationSec: 0.4,
    gapSec: 0.18,
    hissy: false
  },
  {
    intentKey: 'scold',
    keywords: ['不许', '别动', '走开', '不行', '坏', '调皮', '打', '罚', '不可以', '停下'],
    catText: '嘶——喵呜！',
    catMeaning: '（猫语：不开心，别烦我！）',
    basePitchHz: 560,
    syllableCount: 2,
    syllableDurationSec: 0.24,
    gapSec: 0.12,
    hissy: true
  },
  {
    intentKey: 'comfort',
    keywords: ['想你', '担心', '害怕', '怎么', '怎么了', '没事', '别怕', '乖宝'],
    catText: '喵呜…喵～',
    catMeaning: '（猫语：我有点不安，你能陪陪我吗？）',
    basePitchHz: 400,
    syllableCount: 2,
    syllableDurationSec: 0.36,
    gapSec: 0.16,
    hissy: false
  },
  {
    intentKey: 'leave',
    keywords: ['再见', '拜拜', '出门', '上班', '走了', '回见'],
    catText: '喵…喵？',
    catMeaning: '（猫语：你要去哪儿？早点回来陪我）',
    basePitchHz: 440,
    syllableCount: 2,
    syllableDurationSec: 0.34,
    gapSec: 0.16,
    hissy: false
  }
];

const DEFAULT_HUMAN_INTENT: HumanIntentRule = {
  intentKey: 'generic',
  keywords: [],
  catText: '喵呜？喵～',
  catMeaning: '（猫语：喵？它歪着头看你，好像没太听懂）',
  basePitchHz: 450,
  syllableCount: 2,
  syllableDurationSec: 0.3,
  gapSec: 0.13,
  hissy: false
};

export function translateHumanToCat(rawText: string): CatTranslation {
  const text: string = rawText.trim();
  let matched: HumanIntentRule = DEFAULT_HUMAN_INTENT;
  let found: boolean = false;

  for (const rule of HUMAN_INTENT_RULES) {
    if (found) {
      break;
    }
    for (const keyword of rule.keywords) {
      if (text.includes(keyword)) {
        matched = rule;
        found = true;
        break;
      }
    }
  }

  const excited: boolean = text.includes('！') || text.includes('!') || text.includes('快') ||
    text.includes('急');
  const gentle: boolean = text.includes('乖') || text.includes('亲') || text.includes('抱') ||
    text.includes('慢慢');

  let basePitch: number = matched.basePitchHz;
  let syllableDuration: number = matched.syllableDurationSec;
  if (excited) {
    basePitch *= 1.12;
    syllableDuration *= 0.88;
  }
  if (gentle) {
    basePitch *= 0.95;
    syllableDuration *= 1.1;
  }

  const voice: MeowVoiceSpec = {
    basePitchHz: Math.round(basePitch),
    syllableCount: matched.syllableCount,
    syllableDurationSec: Math.round(syllableDuration * 1000) / 1000,
    gapSec: matched.gapSec,
    hissy: matched.hissy
  };
  const translation: CatTranslation = {
    intentKey: matched.intentKey,
    humanText: text,
    catText: matched.catText,
    catMeaning: matched.catMeaning,
    voice: voice
  };
  return translation;
}

export function translateCatToMandarin(features: CatVoiceFeatures): string {
  const urgent: boolean = features.pitchHz > 500;
  const longCall: boolean = features.rawDurationSec > 1.5;

  if (features.topClass === 1) {
    if (urgent) {
      return '喵呜！喵呜！（我饿了，快给我开罐头吧！）';
    }
    return '喵～呜～（有点饿了，有吃的吗？）';
  }
  if (features.topClass === 0) {
    if (longCall) {
      return '喵～呜喵～（好舒服呀，继续摸摸我，别停嘛）';
    }
    return '喵～（蹭蹭你，我喜欢你，再陪我一会儿）';
  }
  if (features.topClass === 2) {
    if (urgent) {
      return '呜喵——！（我有点害怕，你在哪儿？快来陪陪我）';
    }
    return '呜喵……（我有点不安，你能来看看我吗？）';
  }
  return '喵？（听不太懂，再说一次？）';
}
