/* subtitles.js: כתוביות אוטומטיות להקלטה, בתוך הדפדפן (אושר על ידי אורי, 10/12/2026).
 * Whisper, מודל זיהוי הדיבור של OpenAI, רץ כאן דרך transformers.js. הספרייה מגיעה מ-jsdelivr והמודל,
 * פעם אחת, מ-Hugging Face; הדפדפן שומר את שניהם במטמון. ההקלטה לא יוצאת מהמחשב.
 *
 *   C.subtitles.transcribe(blob, { from, to, model, onProgress })  →  [{ a, b, text }]  (זמנים בהקלטה)
 *   C.subtitles.fake = (samples, rate) => chunks   לבדיקות: במקום המודל (chunks כמו של transformers.js)
 */
window.C = window.C || {};
C.subtitles = (() => {
  const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3/dist/transformers.min.js';
  const MODELS = { fast: 'Xenova/whisper-base.en', good: 'Xenova/whisper-small.en' };
  const RATE = 16000;        // מה ש-Whisper שומע
  const WINDOW = 28;         // שניות לכל קריאה למודל (הוא מאומן על 30)
  const MAX_CHARS = 56;      // שורת כתוביות ארוכה מזה מתפצלת
  const MIN_LEN = 0.8;       // שורה לא נעלמת מהר מזה
  const MAX_SECONDS = 7;     // שורה לא נשארת יותר מזה

  const pipes = {};
  async function pipeFor(key, onProgress) {
    if (pipes[key]) return pipes[key];
    const lib = await import(LIB);
    lib.env.allowLocalModels = false;
    const files = {};
    const progress = (p) => {
      // ההורדה מתקדמת קובץ-קובץ; המספר שמוצג הוא הממוצע של מה שכבר ידוע
      if (p.status === 'progress' && p.file) files[p.file] = p.progress || 0;
      const all = Object.values(files);
      if (p.status === 'ready') onProgress({ phase: 'load' });
      else if (all.length) onProgress({ phase: 'download', pct: Math.round(all.reduce((s, x) => s + x, 0) / all.length) });
    };
    pipes[key] = lib.pipeline('automatic-speech-recognition', MODELS[key] || MODELS.fast, { progress_callback: progress });
    pipes[key].catch(() => { delete pipes[key]; });
    return pipes[key];
  }

  /** הקול של הקטע, מונו ב-16kHz */
  async function samplesOf(blob, from, to) {
    const buf = await blob.arrayBuffer();
    const audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(buf);
    const a = Math.max(0, Math.floor(from * audio.sampleRate)), b = Math.min(audio.length, Math.ceil(to * audio.sampleRate));
    const out = new Float32Array(Math.max(0, b - a));
    for (let ch = 0; ch < audio.numberOfChannels; ch++) {
      const d = audio.getChannelData(ch);
      for (let i = 0; i < out.length; i++) out[i] += d[a + i] / audio.numberOfChannels;
    }
    return { samples: out, rate: audio.sampleRate };
  }

  /** נקודות חיתוך: בערך כל WINDOW שניות, במקום הכי שקט שבסביבה כדי לא לחתוך מילה */
  function cuts(samples, rate) {
    const total = samples.length / rate;
    const out = [0];
    for (let t = WINDOW; t < total - 2; t += WINDOW) {
      let best = t, quiet = Infinity;
      for (let s = t - 3; s <= t + 1; s += 0.1) {
        const i = Math.floor(s * rate), n = Math.floor(0.2 * rate);
        let e = 0;
        for (let j = i; j < i + n && j < samples.length; j += 2) e += samples[j] * samples[j];
        if (e < quiet) { quiet = e; best = s; }
      }
      out.push(best);
      t = best;
    }
    out.push(total);
    return out;
  }

  /** קטעי Whisper → שורות כתוביות. המודל מחזיר מילה-מילה עם זמנים (return_timestamps: 'word'; עם
   *  הדיוק המכווץ של המודל, זמנים לכל משפט חוזרים ריקים). קטע עם כמה מילים (המנוע המדומה בבדיקות)
   *  מתפצל למילים לפי האורך. שורה חדשה נפתחת בסוף משפט, כשהשורה מתארכת מדי, אחרי שתיקה, או
   *  כשהשורה נמשכת יותר מדי זמן. */
  function lines(chunks, offset, end) {
    const words = [];
    for (const c of chunks) {
      const text = (c.text || '').replace(/\s+/g, ' ').trim();
      if (!text) continue;
      const a = offset + (c.timestamp?.[0] ?? 0), b = Math.min(end, offset + (c.timestamp?.[1] ?? end - offset));
      const parts = text.split(' ');
      const chars = parts.reduce((n, w) => n + w.length, 0) || 1;
      let t = a;
      for (const w of parts) {
        const d = Math.max(0, b - a) * w.length / chars;
        words.push({ a: t, b: t + d, text: w });
        t += d;
      }
    }
    const out = [];
    let cur = null;
    for (const w of words) {
      // המודל מחזיר "high -level" כשתי מילים: חצי מילה שמתחיל במקף נדבק לקודמת בלי רווח
      if (cur && (w.text.startsWith('-') || cur.text.endsWith('-'))) { cur.text += w.text; cur.b = w.b; continue; }
      const endsSentence = cur && /[.!?]["')]*$/.test(cur.text);
      const tooLong = cur && cur.text.length + 1 + w.text.length > MAX_CHARS;
      const pause = cur && w.a - cur.b > 0.7;
      const slow = cur && w.b - cur.a > MAX_SECONDS;
      if (!cur || endsSentence || tooLong || pause || slow) {
        if (cur) out.push(cur);
        cur = { a: w.a, b: w.b, text: w.text };
      } else {
        cur.text += ' ' + w.text;
        cur.b = w.b;
      }
    }
    if (cur) out.push(cur);
    // שורה קצרצרה נשארת על המסך לפחות MIN_LEN, אם השורה הבאה לא מתחילה קודם
    for (let i = 0; i < out.length; i++) {
      const next = out[i + 1]?.a ?? end;
      if (out[i].b - out[i].a < MIN_LEN) out[i].b = Math.min(next, out[i].a + MIN_LEN);
    }
    return out.map((l) => ({ a: round(l.a), b: round(Math.max(l.b, l.a + 0.3)), text: l.text }));
  }

  const round = (x) => Math.round(x * 100) / 100;

  async function transcribe(blob, { from = 0, to = Infinity, model = 'fast', onProgress = () => {} } = {}) {
    onProgress({ phase: 'load' });
    const { samples, rate } = await samplesOf(blob, from, to);
    if (!samples.length) return [];
    const asr = C.subtitles.fake ? null : await pipeFor(model, onProgress);
    const points = cuts(samples, rate);
    const out = [];
    for (let i = 0; i + 1 < points.length; i++) {
      onProgress({ phase: 'listen', pct: Math.round((100 * i) / (points.length - 1)) });
      const part = samples.subarray(Math.floor(points[i] * rate), Math.floor(points[i + 1] * rate));
      const result = C.subtitles.fake
        ? { chunks: C.subtitles.fake(part, rate, from + points[i]) }
        : await asr(part, { return_timestamps: 'word' });
      const chunks = result.chunks?.length ? result.chunks : (result.text ? [{ timestamp: [0, points[i + 1] - points[i]], text: result.text }] : []);
      out.push(...lines(chunks, from + points[i], from + points[i + 1]));
    }
    onProgress({ phase: 'listen', pct: 100 });
    return out;
  }

  return { transcribe, MODELS, lines, fake: null };
})();
