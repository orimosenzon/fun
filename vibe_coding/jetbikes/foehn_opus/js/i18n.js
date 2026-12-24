// Language: Hebrew (default) or English. Chosen by ?lang= in the URL (so a shared link opens in
// that language), else the last choice saved on this device, else Hebrew.
// Static text in index.html carries data-i18n="key"; its Hebrew original stays in the HTML.
const KEY = 'foehn-opus.lang';
const q = new URLSearchParams(location.search).get('lang');
let saved = null; try { saved = localStorage.getItem(KEY); } catch { /* private mode */ }
export let lang = q === 'en' || q === 'he' ? q : saved === 'en' ? 'en' : 'he';

const HE = {
  'ui.title': 'FÖHN · גרסת אופוס',
  'reason.ground': 'פגעת בקרקע', 'reason.hard': 'נחיתה קשה מדי', 'reason.water': 'נפלת למים', 'reason.tree': 'עץ', 'reason.building': 'בניין',
  'reason.ring': 'פגעת בטבעת', 'reason.wall': 'פגעת בחומה', 'reason.bounds': 'יצאת מגבולות העמק', 'reason.fuel': 'נגמר הדלק',
  'hud.best': 'השיא שלך: ', 'hud.noBest': 'עוד אין לך שיא כאן', 'hud.cp': 'נקודה', 'hud.penalty': 'עונשין', 'hud.pts': "נק'",
  'time.morning': 'בוקר', 'time.noon': 'צהריים', 'time.afternoon': 'אחר הצהריים', 'time.golden': 'שעת הזהב', 'time.dusk': 'דמדומים', 'time.night': 'לילה',
  'load.valley': 'טוען את העמק…', 'load.trees': 'שותל 150,000 עצים…', 'load.mountains': 'מגלף את ההרים…', 'load.shadows': 'מטיל צללים…',
  'load.forest': 'יער…', 'load.village': 'כפר ובקתות…', 'load.sun': 'מדליק את השמש…', 'load.engines': 'מחמם מנועים…',
  'hint.first': '<kbd>↓</kbd> להמריא · <kbd>W</kbd> להאיץ · <kbd>←</kbd> <kbd>→</kbd> לפנות · בסוף: <kbd>Shift</kbd> לבלום, <kbd>↑</kbd> לנחות על המעגל',
  'hint.free': '<kbd>E</kbd> וחץ (או תנועת עכבר חדה): סלטות וגלגולים · <kbd>1</kbd>..<kbd>8</kbd> תרגילי רוכב · <kbd>Q</kbd> מצב אירובטי · מהר ונמוך = נקודות',
  'set.mouse': 'עכבר: ', 'mouse.0': 'כבוי', 'mouse.1': 'עדין', 'mouse.2': 'רגיל', 'mouse.3': 'מהיר', 'set.mInv': 'עכבר קדימה: ', 'mInv.norm': 'האף עולה', 'mInv.inv': 'האף יורד', 'mouse.click': 'לחיצה על המסך: לטוס עם העכבר',
  'trick.back': 'סלטה לאחור', 'trick.front': 'סלטה קדימה', 'trick.rollR': 'גלגול ימינה', 'trick.rollL': 'גלגול שמאלה', 'trick.corkR': 'חולץ פקקים ימינה', 'trick.corkL': 'חולץ פקקים שמאלה', 'trick.spinR': 'סיבוב 360 ימינה', 'trick.spinL': 'סיבוב 360 שמאלה', 'trick.whipR': 'וויפ ימינה', 'trick.whipL': 'וויפ שמאלה',
  'trick.superman': 'סופרמן', 'trick.nohander': 'בלי ידיים', 'trick.nacnac': 'נאק-נאק', 'trick.cancan': 'קאן-קאן', 'trick.heelclicker': 'נקישת עקבים', 'trick.hart': 'עמידת ידיים', 'trick.cliff': 'תלוי על המצוק', 'trick.rocksolid': 'רוק סוליד',
  'stunt.low': 'נמוך מדי לפעלול', 'stunt.air': 'פעלולים רק באוויר', 'chain.best': 'השרשרת הטובה ביותר!', 't.trick': 'סלטה',
  'acro.on': 'מצב אירובטי', 'acro.keys': '<kbd>←</kbd> <kbd>→</kbd> גלגול · <kbd>↓</kbd> למשוך · <kbd>A</kbd> <kbd>D</kbd> הגה · <kbd>Q</kbd> יציאה', 'acro.off': 'המחשב מיישר וחוזר לנהוג', 'acro.net': 'קרוב מדי לקרקע: המחשב לוקח את האופנוע', 'acro.air': 'מצב אירובטי רק באוויר', 'acro.badge': 'אירובטי', 'acro.rec': 'המחשב מיישר', 'trick.loop': 'לופ', 'trick.roll': 'גלגול',
  'hint.hunt': '<kbd>F</kbd> יורה לאן שהאף מצביע · העיגול הלבן הוא קו האש · רחוק? כוון קצת מעל הבלון', 'gun.miss': 'החטאה · 2+ שנ\'', 'hud.balloons': 'בלונים', 'fin.shots': 'יריות ',
  'hint.ring': 'בפיר: <kbd>↑</kbd> לרדת, לאט · במנהרה: דרך הפתח המואר של כל דלת · <kbd>Shift</kbd> בולם',
  'ring.s1': 'מעבר לאגם: החלק של העמק שיקיר עוד לא ראה', 'ring.s2': 'הכפר האחרון', 'ring.s3': 'אגם שני. ובאמצע שלו, אי', 'ring.s4': 'חור באדמה. עוצרים מעליו ויורדים לאט',
  'ring.shaft.t': 'הטבעת השנייה', 'ring.shaft.s': 'מנהרה בהיקף 31 קילומטר, מתחת להרים. אף אחד לא סיפר עליה', 'ring.door': 'דלתות המקטעים נשארו פתוחות למחצה: עוברים בפתח המואר',
  'ring.end': 'האולם שקט. בקיר דלת פלדה עגולה, ומעליה שלט: ANNEAU II. הטבעת השנייה קיימת. מה שאבא השאיר כאן מחכה מאחורי הדלת. המשך יבוא.',
  'brief.title': 'השורה האחרונה', 'brief.he': '"הייתה טבעת שנייה. גדולה מזו שמראים למבקרים. אף פעם לא הפעלנו אותה, ואף אחד לא יספר לך שחפרו אותה. מה שהשארתי שם הוא בשביל הילד, כשיגדל."',
  'brief.note': 'זאת השורה שבשולי התרשים. אבא של יקיר עבד ב-CERN, והוא כותב על מאיץ אחר, סודי, שננטש. איפה הוא? את זה הוא לא כותב. אבל ליד השורה יש שרבוט קטן: עיגול גדול, שני אגמים, ונקודה אחת באגם הקטן.',
  'brief.go': 'לצאת לדרך',
  'hint.castle': 'לאט בין החומות. <kbd>Shift</kbd> בולם, ובמהירות נמוכה האופנוע מסתובב כמעט במקום',
  'card.gold': 'זהב: ', 'card.noClock': 'בלי שעון', 'card.best': 'שיא: ',
  'set.time': 'שעה: ', 'set.quality': 'איכות: ', 'q.low': 'נמוכה', 'q.medium': 'בינונית', 'q.high': 'גבוהה',
  'set.axis': 'ציר גובה: ', 'axis.inv': 'דחיפה = טיפוס', 'axis.norm': 'משיכה = טיפוס',
  'set.wx': 'מזג אוויר: ', 'wx.clear': 'בהיר', 'wx.rain': 'גשם', 'wx.snow': 'שלג', 'set.wind': 'רוח: ', 'wind.0': 'אין', 'wind.1': 'קלה', 'wind.2': 'חזקה', 'wind.3': 'סערה',
  'hi.empty': 'עוד אין טיסות שמורות. טוס עשר שניות ומעלה והטיסה תופיע כאן.', 'hi.watch': 'צפייה', 'hi.film': 'סרטון', 'hi.undone': 'לא הושלמה', 'hi.delq': 'למחוק את הטיסה הזאת?', 'v.unsupported': 'הדפדפן הזה לא יודע להקליט וידאו. נסה ב-Chrome או ב-Edge.',
  'r.rec': 'מכין את הסרטון, תמונה אחרי תמונה. השאר את הלשונית פתוחה עד הסוף · <kbd>Esc</kbd> ביטול', 'r.wrap': 'סוגר את הקובץ…', 'v.failed': 'הכנת הסרטון נכשלה.',
  'clean.on': 'מסך נקי · U מחזיר את המחוונים', 'clean.off': 'המחוונים חזרו',
  'lang.other': 'English', 'mute.on': 'השתקת הקול (M)', 'mute.off': 'הפעלת הקול (M)', 'share': 'שיתוף', 'share.copied': 'הקישור הועתק', 'share.text': 'FÖHN: אופנוע סילון בעמק אלפיני',
  'go': 'צא!', 'perfect': 'מרכז מושלם', 'landed': 'נחיתה!', 'landed.sub': 'להמריא ולהמשיך', 'missed': 'פספסת טבעת: חוזרים ועוברים בה', 'wrongway': 'כיוון הפוך: עוברים מהצד השני',
  'warn.back': 'חזור לעמק!', 'warn.offpad': 'זה לא המעגל: להמריא ולנחות בתוכו', 'warn.heat': 'הליבה התחממה', 'warn.stall': 'הזדקרות', 'warn.fuel': 'דלק אוזל',
  'medal.1': 'מדליית ארד', 'medal.2': 'מדליית כסף', 'medal.3': 'מדליית זהב', 'medal.none': 'בלי מדליה הפעם',
  'fin.newBest': 'שיא אישי חדש! קודם: ', 'fin.firstBest': 'שיא ראשון נקבע', 'fin.best': 'השיא שלך: ',
  'fin.crashes': 'התרסקויות: ', 'fin.misses': 'טבעות שפוספסו: ', 'fin.next': 'למדליה הבאה: ',
  // a challenge link: my record sent to a friend, and a friend's record that arrived in the address
  'chal.btn': 'אתגר חבר', 'chal.back': 'להחזיר אתגר', 'chal.title': 'אתגר חבר', 'card.chal': 'אתגר', 'card.chalFrom': 'אתגר מ-{name}', 'chal.anon': 'חבר',
  'chal.intro': 'שלח קישור, והחבר ייכנס ישר לאירוע הזה ויטוס נגד הרוח של השיא שלך: ', 'chal.name': 'השם שלך (לא חובה)',
  'chal.share': 'שיתוף הקישור', 'chal.copy': 'העתקת הקישור', 'chal.copied': 'הקישור הועתק', 'chal.len': 'אורך הקישור: ', 'chal.chars': ' תווים', 'chal.noGhost': 'הרוח של הריצה הזאת לא נשמרה, הקישור יישא רק את הזמן',
  'chal.text': 'אתגר ב-FÖHN, {ev}: {time}. תנצח את הרוח של {name}?', 'chal.textAnon': 'אתגר ב-FÖHN, {ev}: {time}. תנצח את הרוח?',
  'inv.title': 'קיבלת אתגר', 'inv.from': '{name} מאתגר אותך: ', 'inv.anon': 'חבר מאתגר אותך: ', 'inv.go': 'לקבל את האתגר', 'inv.menu': 'לתפריט',
  'inv.how': 'במירוץ הרוח הכתומה היא של האתגר, והכחולה, אם יש, היא השיא שלך. השיא שלך באירוע הזה נשאר שלך.',
  'inv.bad': 'הקישור הזה לא תקין, או שהוא מגרסה אחרת של המשחק.', 'inv.noEvent': 'הקישור מצביע על אירוע שאין במשחק הזה.', 'inv.badTitle': 'קישור אתגר',
  'hud.chal': 'אתגר', 'fin.won': 'ניצחת את הרוח של {name} ב-{d} שנ\'!', 'fin.lost': 'הרוח של {name} מקדימה אותך ב-{d} שנ\'', 'fin.tie': 'תיקו עם {name}!',
};

const EN = {
  'ui.title': 'FÖHN · Opus version',
  'reason.ground': 'You hit the ground', 'reason.hard': 'Landing too hard', 'reason.water': 'Into the water', 'reason.tree': 'Tree', 'reason.building': 'Building',
  'reason.ring': 'You hit a ring', 'reason.wall': 'You hit the wall', 'reason.bounds': 'You left the valley', 'reason.fuel': 'Out of fuel',
  'hud.best': 'Your best: ', 'hud.noBest': 'No record here yet', 'hud.cp': 'Gate', 'hud.penalty': 'penalty', 'hud.pts': 'pts',
  'time.morning': 'Morning', 'time.noon': 'Noon', 'time.afternoon': 'Afternoon', 'time.golden': 'Golden hour', 'time.dusk': 'Dusk', 'time.night': 'Night',
  'load.valley': 'Loading the valley…', 'load.trees': 'Planting 150,000 trees…', 'load.mountains': 'Carving the mountains…', 'load.shadows': 'Casting shadows…',
  'load.forest': 'Forest…', 'load.village': 'Village and huts…', 'load.sun': 'Lighting the sun…', 'load.engines': 'Warming up the engines…',
  'hint.first': '<kbd>↓</kbd> take off · <kbd>W</kbd> speed up · <kbd>←</kbd> <kbd>→</kbd> turn · at the end: <kbd>Shift</kbd> to brake, <kbd>↑</kbd> to land on the circle',
  'hint.free': '<kbd>E</kbd> and an arrow (or a flick of the mouse): flips and rolls · <kbd>1</kbd>..<kbd>8</kbd> rider tricks · <kbd>Q</kbd> aerobatic mode · fast and low = points',
  'set.mouse': 'Mouse: ', 'mouse.0': 'off', 'mouse.1': 'fine', 'mouse.2': 'normal', 'mouse.3': 'quick', 'set.mInv': 'Mouse forward: ', 'mInv.norm': 'nose up', 'mInv.inv': 'nose down', 'mouse.click': 'Click the screen to fly with the mouse',
  'trick.back': 'Backflip', 'trick.front': 'Frontflip', 'trick.rollR': 'Roll right', 'trick.rollL': 'Roll left', 'trick.corkR': 'Cork right', 'trick.corkL': 'Cork left', 'trick.spinR': '360 right', 'trick.spinL': '360 left', 'trick.whipR': 'Whip right', 'trick.whipL': 'Whip left',
  'trick.superman': 'Superman', 'trick.nohander': 'No-hander', 'trick.nacnac': 'Nac-nac', 'trick.cancan': 'Can-can', 'trick.heelclicker': 'Heel clicker', 'trick.hart': 'Hart attack', 'trick.cliff': 'Cliffhanger', 'trick.rocksolid': 'Rock solid',
  'stunt.low': 'Too low for a stunt', 'stunt.air': 'Stunts only in the air', 'chain.best': 'Best chain!', 't.trick': 'flip',
  'h.mouse': 'Fly with the mouse. Click the screen once and it is yours; <kbd>Esc</kbd> gives it back. The mouse is not a stick, it points: put the blue mark on a ring, and the bike flies there and stays on it. Pushed out to the edge the mark turns gold, and the bike goes on turning until you pull back a little. The <b>wheel</b> is the throttle (10 km/h a notch), the <b>right button</b> is the overdrive, and the <b>left button</b> fires where there is a gun and is the overdrive everywhere else. The arrows still work, and always win. In aerobatic mode the mouse turns the bike itself: a flick is a roll, and it stops exactly where the hand stopped',
  'h.trick': 'Tricks, in the air. <kbd>E</kbd> with a direction (an arrow, or a flick of the mouse): <kbd>↓</kbd> backflip, <kbd>↑</kbd> frontflip, <kbd>←</kbd> <kbd>→</kbd> rolls, two arrows together for a cork or a whip, <kbd>A</kbd> <kbd>D</kbd> a 360. <kbd>E</kbd> alone is a backflip, and pressed again on the way round it is one more turn. The computer turns the bike over in a second and a half, a few metres of height are enough',
  'h.pose': 'The rider\'s own tricks, for as long as the key is held: superman, no-hander, nac-nac, can-can, heel clicker, hart attack, cliffhanger, rock solid. With the hands off the bars there is less stick, so let go of the key in time. A figure inside a flip, and one trick after another without a pause, multiply each other',
  'acro.on': 'Aerobatic mode', 'acro.keys': '<kbd>←</kbd> <kbd>→</kbd> roll · <kbd>↓</kbd> pull · <kbd>A</kbd> <kbd>D</kbd> rudder · <kbd>Q</kbd> leave', 'acro.off': 'The computer levels the bike and takes over', 'acro.net': 'Too close to the ground: the computer takes the bike', 'acro.air': 'Aerobatic mode only in the air', 'acro.badge': 'AEROBATIC', 'acro.rec': 'RECOVERING', 'trick.loop': 'Loop', 'trick.roll': 'Roll',
  'h.acro': 'Aerobatic mode, on and off (in the air). The keys now turn the bike itself: <kbd>←</kbd> <kbd>→</kbd> roll it, <kbd>↓</kbd> <kbd>↑</kbd> pull and push the nose, <kbd>A</kbd> <kbd>D</kbd> are the rudder. Let go and it holds whatever attitude you left it in', 't.acro': 'acro',
  'h.acro2': 'Aerobatics: hold <kbd>↓</kbd> all the way round for a loop (about 4 g; start at 200 km/h or more), hold <kbd>←</kbd> or <kbd>→</kbd> for a roll, and let go a little early: close to upright, on its side, on its back, level or vertical the bike settles into exactly that. The path follows the nose, and the computer carries the weight wherever the nozzles can. On its back they cannot: there the bike falls, so keep pulling. On its side the weight hangs on the side nozzles and heats the core. <kbd>Q</kbd> again and the computer rolls upright and levels off; it also takes the bike back by itself when the ground is too close to recover later.',
  'hint.hunt': '<kbd>F</kbd> fires where the nose points · the white circle is the line of fire · far away? aim a little above the balloon', 'gun.miss': 'Miss · +2 s', 'hud.balloons': 'Balloons', 'fin.shots': 'Shots ', 't.fire': 'Fire',
  'h.fire': 'The nose gun (in the Balloon Hunt and in free flight). One round where the nose points, every second and a half. The round is slow and drops on its way: for a far target aim a little above it. Every shot shoves the bike back, throws its nose up and heats the core.',
  'ev.day.name': 'A Day in the Valley', 'ev.day.tag': 'From morning to dusk: herds in the meadow, the village, the lake, rain in the gorge, a snow storm on the ridge, the fortress, and home to land',
  'ev.hunt.name': 'Balloon Hunt', 'ev.hunt.tag': 'Ten balloons, one gun in the nose. You aim with the whole bike, and every miss costs two seconds',
  'hint.ring': 'In the shaft: <kbd>↑</kbd> to go down, slowly · in the tunnel: through the lit opening of each door · <kbd>Shift</kbd> brakes',
  'ring.s1': 'Past the lake: the part of the valley Yakir has never seen', 'ring.s2': 'The last hamlet', 'ring.s3': 'A second lake. And in the middle of it, an island', 'ring.s4': 'A hole in the ground. Stop above it and go down slowly',
  'ring.shaft.t': 'The Second Ring', 'ring.shaft.s': 'A tunnel 31 kilometres round, under the mountains. Nobody ever spoke of it', 'ring.door': 'The sector doors were left half open: fly through the lit opening',
  'ring.end': 'The hall is silent. In the wall, a round steel door, and above it a sign: ANNEAU II. The second ring is real. Whatever his father left here is waiting behind that door. To be continued.',
  'brief.title': 'The last line', 'brief.he': '', 'brief.note': 'This is the line in the margin of the diagram. Yakir\'s father worked at CERN, and he writes of another accelerator, a secret one, abandoned. Where? He does not say. But beside the line there is a small doodle: a large circle, two lakes, and a single dot in the smaller lake.',
  'brief.go': 'Set off',
  'ev.ring.name': 'The Second Ring', 'ev.ring.tag': 'The last line of the diagram: past the lake, after the last hamlet, an island with a hole in the ground. Down the shaft, through five doors, and on to the hall',
  'hint.castle': 'Slowly between the walls. <kbd>Shift</kbd> brakes, and at low speed the bike turns almost on the spot',
  'card.gold': 'Gold: ', 'card.noClock': 'No clock', 'card.best': 'Best: ',
  'set.time': 'Time: ', 'set.quality': 'Quality: ', 'q.low': 'low', 'q.medium': 'medium', 'q.high': 'high',
  'set.axis': 'Pitch: ', 'axis.inv': 'push = climb', 'axis.norm': 'pull = climb',
  'set.wx': 'Weather: ', 'wx.clear': 'clear', 'wx.rain': 'rain', 'wx.snow': 'snow', 'set.wind': 'Wind: ', 'wind.0': 'none', 'wind.1': 'light', 'wind.2': 'strong', 'wind.3': 'storm',
  'hi.empty': 'No flights kept yet. Fly for ten seconds or more and the flight will show up here.', 'hi.watch': 'Watch', 'hi.film': 'Video', 'hi.undone': 'not finished', 'hi.delq': 'Delete this flight?', 'v.unsupported': 'This browser cannot record video. Try Chrome or Edge.',
  'b.hist': 'My flights', 'f.film': 'Download video', 'r.save': 'Download video', 'r.rec': 'Making the video, frame by frame. Keep this tab open until the end · <kbd>Esc</kbd> cancel', 'r.wrap': 'Closing the file…', 'v.failed': 'Making the video failed.',
  'hi.title': 'My flights', 'hi.note': 'Every flight of ten seconds or more is kept in this browser, the last 60 of them. Watch it again or download it as a video.', 'hi.close': 'Close', 'v.ready': 'The video is ready', 'v.save': 'Save file', 'v.share': 'Share',
  'lang.other': 'עברית', 'mute.on': 'Mute the sound (M)', 'mute.off': 'Turn the sound on (M)', 'share': 'Share', 'share.copied': 'Link copied', 'share.text': 'FÖHN: a jet bike in an Alpine valley',
  'go': 'GO!', 'perfect': 'Dead centre', 'landed': 'Landed!', 'landed.sub': 'Take off and carry on', 'missed': 'Missed the ring: come back through it', 'wrongway': 'Wrong way: fly through from the other side',
  'warn.back': 'Back to the valley!', 'warn.offpad': 'Not on the circle: take off and land inside it', 'warn.heat': 'Core overheated', 'warn.stall': 'Stall', 'warn.fuel': 'Low fuel',
  'medal.1': 'Bronze medal', 'medal.2': 'Silver medal', 'medal.3': 'Gold medal', 'medal.none': 'No medal this time',
  'fin.newBest': 'New personal best! Previous: ', 'fin.firstBest': 'First record set', 'fin.best': 'Your best: ',
  'fin.crashes': 'Crashes: ', 'fin.misses': 'Rings missed: ', 'fin.next': 'Next medal: ',
  // a challenge link
  'chal.btn': 'Challenge a friend', 'chal.back': 'Challenge back', 'chal.title': 'Challenge a friend', 'card.chal': 'Challenge', 'card.chalFrom': 'Challenge from {name}', 'chal.anon': 'a friend',
  'chal.intro': 'Send a link: your friend opens this very event and flies against the ghost of your best run: ', 'chal.name': 'Your name (optional)',
  'chal.share': 'Share the link', 'chal.copy': 'Copy the link', 'chal.copied': 'Link copied', 'chal.len': 'Link length: ', 'chal.chars': ' characters', 'chal.noGhost': 'The ghost of this run was not kept; the link carries the time alone',
  'chal.text': 'A FÖHN challenge, {ev}: {time}. Can you beat the ghost of {name}?', 'chal.textAnon': 'A FÖHN challenge, {ev}: {time}. Can you beat the ghost?',
  'inv.title': 'You have been challenged', 'inv.from': '{name} challenges you: ', 'inv.anon': 'A friend challenges you: ', 'inv.go': 'Take the challenge', 'inv.menu': 'Menu',
  'inv.how': 'In the race the orange ghost is the challenge, and the blue one, if any, is your own best. Your record for this event stays yours.',
  'inv.bad': 'This link is broken, or from another version of the game.', 'inv.noEvent': 'The link points at an event this game does not have.', 'inv.badTitle': 'Challenge link',
  'hud.chal': 'Challenge', 'fin.won': 'You beat the ghost of {name} by {d} s!', 'fin.lost': 'The ghost of {name} is ahead by {d} s', 'fin.tie': 'A tie with {name}!',
  // events
  'ev.first.name': 'First Flight', 'ev.first.tag': 'Take off, six wide rings and a landing in the village square',
  'ev.lake.name': 'Lake Sprint', 'ev.lake.tag': 'Low over the water, around the island and back to the pier',
  'ev.gorge.name': 'The Gorge', 'ev.gorge.tag': 'A 900 m climb up a narrow gorge to the upper lake',
  'ev.pass.name': 'Mountain Pass', 'ev.pass.tag': 'Thin air: over the ridge at 2,300 m and a dive back into the valley',
  'ev.courier.name': 'Mountain Courier', 'ev.courier.tag': 'Three precision landings: the ledge hut, the alp hut and the village. Your route, your call',
  'ev.tour.name': 'The Grand Tour', 'ev.tour.tag': 'The whole valley: climb to the pass, a fast run down the gorge, the village and a lap of the island',
  'ev.castle.name': 'The Fortress', 'ev.castle.tag': 'Through the gate, the great hall, the galleries and the keep, out over the abyss and under the bridge',
  'ev.free.name': 'Free Flight', 'ev.free.tag': 'No clock. Points for flying fast and close to the ground',
  // static page (data-i18n)
  'sub': 'A motorcycle without wheels, with a fusion engine. One Alpine valley, a fortress on the mountain, nine events',
  'eng.thrust': 'lift nozzles', 'eng.noz': 'thrust vector', 'eng.rear': 'rear nozzle', 'eng.side': 'side nozzles', 'eng.rpm': 'RPM', 'eng.heat': 'core heat', 'eng.fuel': 'fuel',
  'b.help': 'Keys & help', 'p.title': 'Paused', 'p.resume': 'Resume', 'p.restart': 'Restart', 'p.menu': 'Main menu', 'p.keys': 'Keys',
  'p.replay': 'Replay <kbd>V</kbd>', 'f.replay': 'Replay <kbd>V</kbd>', 'r.tag': 'REPLAY', 'r.hint': '<kbd>Esc</kbd> back · <kbd>Space</kbd> pause · <kbd>←</kbd> <kbd>→</kbd> skip · <kbd>C</kbd> next shot',
  'f.retry': 'Again <kbd>R</kbd>', 'f.next': 'Next event', 'f.menu': 'Menu',
  'h.title': 'How to fly',
  'h.intro': 'You ride a motorcycle with no wheels and no wings. Between your knees is a fusion core that heats air, and its thrust is four times the weight of the bike. The flight computer does the hard part: you ask for a direction, height and speed, and it decides how much air leaves through the four lift nozzles where the wheels used to be and how much through the rear nozzle. The air gives no lift: everything that holds you up, turns you and speeds you up is thrust.',
  'h.turn': 'Turn. The bike banks by itself, up to 3.4 g. Hold the key for a hairpin: the computer sheds speed and swings you round in a small space, then gives the speed back when you let go',
  'h.pitch': 'Pull to climb, push to descend (can be flipped in the settings). In flight, pushing is an elevator: the nose drops at once and the rear nozzle drives the bike into a dive faster than a fall. The computer still will not let you dive into the ground',
  'b.story': 'The story', 'b.cred': 'Thanks', 'c.title': 'Thanks', 'c.intro': 'FÖHN gets better thanks to the people who fly it and write about how it felt. A suggestion that made it into the game is listed here with the name of whoever made it.',
  'c.ideas': 'Suggestions from riders', 'c.reshef.who': 'Reshef Meir', 'c.reshef.what': 'Diving with an elevator: push the nose down and it drops at once, and the rear nozzle drives the bike downward. Before, pushing only cut the thrust, and it was hard to get down fast when you needed to.', 'c.reshef.when': 'November 2026',
  'c.assets': 'Art and models', 'c.assets.text': 'Farm and wild animals, rocks and plants: <a href="https://quaternius.com" target="_blank" rel="noopener">Quaternius</a> (CC0)<br>Ground photographs: <a href="https://polyhaven.com" target="_blank" rel="noopener">Poly Haven</a> (CC0)',
  'h.speed': 'Target speed up and down. The computer holds it',
  'h.boost': 'Overdrive: 50% more forward thrust, up to 450 km/h. About 7 seconds until the core overheats; it cools faster in fast flight',
  'h.brake': 'Brake: air brake, and the lift nozzles swing forward, down to a hover',
  'h.strafe': 'The side nozzles. In a hover: slide sideways, for a precise landing. In flight: a side kick, a straight shove of more than 1 g to that side, at once, without banking and without turning the nose. It heats the core like the overdrive',
  'h.wx': 'Weather and wind are set in the main menu. Rain and snow change what you see. The wind changes the flying: the stronger it is, the harder and less predictable its gusts, and they come from every side. The wind gauge beside the speedometer shows where it is pushing you right now.',
  'h.cam': 'Camera: chase, close, rider’s eyes, cinematic',
  'h.misc': 'Restart · Pause · Mute',
  'h.clean': 'Clean screen: every gauge disappears and only the bike and the land are left. Press again to bring them back', 'clean.on': 'Clean screen · U brings the gauges back', 'clean.off': 'Gauges back',
  'h.land': 'Landing: brake to a hover above the circle, then push <kbd>↑</kbd> gently. The computer slows the descent near the ground and cuts the engines on touchdown; the event ends once you are resting inside the circle. Gamepads are supported.',
  'h.close': 'Got it',
  't.up': 'fast', 't.down': 'slow', 't.boost': 'burn', 't.brake': 'brake',
};

const DICT = { he: HE, en: EN };
export const t = (k) => DICT[lang][k] ?? HE[k] ?? k;
// a text with {holes} filled in, and text made safe for innerHTML (a name that arrived in a link is not ours)
export const tf = (k, o) => t(k).replace(/\{(\w+)\}/g, (_, n) => (o[n] ?? ''));
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const evName = (ev) => (lang === 'en' && EN[`ev.${ev.id}.name`]) || ev.name;
export const evTag = (ev) => (lang === 'en' && EN[`ev.${ev.id}.tag`]) || ev.tag;

// the link to this page in the current language
export function langUrl() { const u = new URL(location.href); u.searchParams.set('lang', lang); return u.href; }

const orig = new Map();
export function applyStatic() {
  const root = document.documentElement; root.lang = lang; root.dir = lang === 'en' ? 'ltr' : 'rtl';
  document.title = t('ui.title');
  for (const el of document.querySelectorAll('[data-i18n]')) {
    if (!orig.has(el)) orig.set(el, el.innerHTML);
    el.innerHTML = lang === 'he' ? orig.get(el) : (EN[el.dataset.i18n] ?? orig.get(el));
  }
}

export function setLang(l) {
  lang = l;
  try { localStorage.setItem(KEY, l); } catch { /* private mode */ }
  history.replaceState(null, '', langUrl());
  applyStatic();
}
applyStatic();
