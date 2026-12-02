// מודל צעצוע: שד כמסה על קפיץ ומשכך, שמוסע מלמטה ע"י תנועת הגו.
// מכויל לסדרי הגודל של קבוצת המחקר בפורטסמות (ראו README בדף).
(function (root) {
  // מסה משוערת לשד אחד, ק"ג (קירוב גס, טבלאות שונות נותנות ערכים שונים)
  const CUPS = [
    { id: 'A', mass: 0.2 }, { id: 'B', mass: 0.3 }, { id: 'C', mass: 0.43 },
    { id: 'D', mass: 0.6 }, { id: 'E', mass: 0.8 }, { id: 'F', mass: 1.0 },
    { id: 'G', mass: 1.25 }, { id: 'H', mass: 1.5 },
  ];
  // תנועת הגו האנכית: טווח (מ') ותדר צעדים (הרץ)
  const ACTIVITIES = {
    stand: { label: 'עמידה', p2p: 0.0, f: 1.0 },
    walk: { label: 'הליכה', p2p: 0.035, f: 1.8 },
    jog: { label: 'ריצה קלה', p2p: 0.075, f: 2.7 },
    run: { label: 'ריצה מהירה', p2p: 0.09, f: 3.0 },
    jump: { label: 'קפיצות', p2p: 0.16, f: 2.2 },
  };
  // תוספת קשיחות (N/m) ושיכוך מהחזייה
  const BRAS = {
    none: { label: 'בלי חזייה', kb: 0, zb: 0 },
    everyday: { label: 'חזייה יומיומית', kb: 90, zb: 0.1 },
    compression: { label: 'ספורט: דחיסה', kb: 250, zb: 0.25 },
    encap: { label: 'ספורט: עטיפה (כוסות נפרדות)', kb: 400, zb: 0.33 },
    combo: { label: 'ספורט: עטיפה + דחיסה', kb: 520, zb: 0.4 },
  };
  const K0 = 120;   // קשיחות הרקמה עצמה (עור, רצועות קופר), לחזה בגודל D
  const Z0 = 0.45;  // שיכוך עצמי
  const G = 9.81;

  function torso(act, t) {
    const w = 2 * Math.PI * act.f, A = act.p2p / 2;
    // צורה לא סימטרית: נחיתה חדה יותר מהמעוף
    const y = A * (Math.cos(w * t) * 0.85 + 0.15 * Math.cos(2 * w * t));
    const a = -A * w * w * (Math.cos(w * t) * 0.85 + 0.6 * Math.cos(2 * w * t));
    return { y, a };
  }

  function params(o) {
    const cup = CUPS.find(c => c.id === o.cup) || CUPS[3];
    const bra = BRAS[o.bra] || BRAS.none;
    const fit = o.fit == null ? 1 : o.fit;            // 0..1, 1 = מידה מדויקת
    const minutes = o.minutes || 0;                    // זמן פעילות: הבד נמתח
    const fatigue = 1 - 0.4 * (1 - Math.exp(-minutes / 25));
    const eff = (0.45 + 0.55 * fit) * fatigue;
    const m = cup.mass;
    const kb = bra.kb * eff * Math.sqrt(m / 0.6);      // חזייה טובה לחזה גדול בנויה חזק יותר
    const k0 = K0 * Math.pow(m / 0.6, 0.15);
    const k = k0 + kb;
    const z = Z0 + bra.zb * eff;
    const c = 2 * z * Math.sqrt(k * m);
    return { m, k, c, kb, share: kb / k };
  }

  function simulate(o) {
    const act = ACTIVITIES[o.activity] || ACTIVITIES.jog;
    const p = params(o);
    const dt = 1 / 2000, T = 8, keep = 2;
    let x = 0, v = 0, t = 0;
    let lo = Infinity, hi = -Infinity, vmax = 0, amax = 0, fmax = 0;
    const trace = [];
    for (let i = 0; t < T; i++, t += dt) {
      const tr = torso(act, t);
      const acc = -(p.k / p.m) * x - (p.c / p.m) * v - tr.a;
      v += acc * dt; x += v * dt;
      if (t > T - keep) {
        lo = Math.min(lo, x); hi = Math.max(hi, x);
        vmax = Math.max(vmax, Math.abs(v));
        const absA = Math.abs(acc + tr.a);
        amax = Math.max(amax, absA);
        fmax = Math.max(fmax, Math.abs(p.k * x + p.c * v) + p.m * G);
        if (i % 20 === 0) trace.push([t - (T - keep), x, tr.y]);
      }
    }
    const sag = p.m * G / p.k; // שקיעה סטטית מתחת לנקודת המנוחה
    return {
      p2p: act.p2p ? hi - lo : 0, vmax: act.p2p ? vmax : 0, amaxG: amax / G,
      forceN: fmax, forceRatio: fmax / (p.m * G), sag, share: p.share, mass: p.m, trace,
    };
  }

  const api = { CUPS, ACTIVITIES, BRAS, simulate, torso, params };
  if (typeof module !== 'undefined') module.exports = api; else root.BraSim = api;
})(this);
