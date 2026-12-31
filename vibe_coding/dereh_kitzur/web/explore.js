/* מצב תעופה - flying over the moshava to find its shortcuts.
 *
 * The rest of the app answers "where is the shortcut I already know about".
 * This answers the other question: what is out there. You take off over the
 * satellite image, steer with the mouse, and trails light up as you come near
 * them - nothing is drawn until you are close enough to have found it. The
 * photos that are attached to a trail hang in the air above it and grow as
 * you close in, so a picture is a thing you fly towards.
 *
 * Built on the map that is already here rather than on a 3D engine. MapLibre
 * already holds the satellite raster, the terrain, and a camera that tilts to
 * 80 degrees; what it does not have is a flight model. So the whole of this
 * file is really three things: a camera that thinks in metres above the
 * ground, a reveal rule that decides what you have discovered, and an engine
 * you can hear.
 *
 * The camera is honest. `alt` is a real height in metres, and the zoom handed
 * to the map is derived from it through MapLibre's own projection geometry
 * (see `zoomFor`). That is what makes the photos grow correctly on approach -
 * they are sized in world metres and projected, not scaled by a fudge factor.
 *
 * The controls are an aircraft's, loosely. The mouse is the stick: where the
 * cursor sits left or right of the middle of the screen is how hard you turn,
 * no button held. The button is the throttle - held, the engine spools up;
 * released, it winds down. W and S are the elevator, nose down and nose up.
 * A and D roll, all the way round if you keep them down, and a bank turns you
 * the way a bank does. The point of all of it is to be able to see a photo in
 * the distance and simply go there.
 *
 * Since 16/9/2026 there are two aircraft on the button. The jet is the one
 * described above. The balloon takes the same hands - mouse, button, arrows -
 * and answers them the way a balloon would: the up arrow is a burner that
 * heats air which lifts you some seconds later and goes on lifting after you
 * let go, the down arrow is the valve that lets that air out, and nothing
 * but the burner makes a sound. Its numbers come from a real one; see the
 * tuning block for the balloon and `balloonControls` for the flight.
 *
 * Since 18/9/2026 there is a third: the jet bike from the fable project,
 * brought over whole (bike.js). It is the one aircraft here you can see -
 * a chase camera sits behind it, and the bike, its rider and its flames are
 * drawn by Three.js on a transparent canvas over the map, with the camera
 * of that scene rebuilt every frame from the map's own, so the two never
 * disagree about where the ground is. Its hands are fable's: the arrows
 * lean the rider, W and S are the throttle grip, E and D climb and descend
 * with the flight computer flying the lift nozzles, Space is the burner,
 * Shift and Z and X are the reaction thrusters; and the mouse is the lean
 * too, both axes, with the button on the throttle, so one hand can fly it.
 * It can land, and it can crash. See `bikeControls`.
 *
 * Since 25/11/2026 there are five on the button, and the fifth is a car:
 * the Tesla Roadster of the roadster project, flying on the F-5's fusion
 * core (car_rig.js, car_core.js). To this file it is a third bike - the
 * same rig, the same hands, the same chase camera - and its second view is
 * the driver's seat.
 *
 * Since 9/12/2026 there is a sixth, and it is not a machine: a sparrowhawk
 * (raptor.js draws it, `hawkControls` flies it). It takes the balloon's
 * picture - the map through the long lens, banked in CSS - and a flight of
 * its own: it glides and sinks, beats to climb and tires of beating, folds
 * its wings and stoops, rides the warm air where there is some, and lands
 * on whatever is under it. The same day the balloon got company: birds of
 * prey that circle it and sit on its rim, and the choice, for both of the
 * quiet aircraft, to fly over the moshava as a model (model3d.js) and not
 * only as a photograph.
 */
'use strict';

const Explore = (() => {

  /* ---------- tuning ----------
   *
   * Speeds and ranges scale with altitude, all of them. Ground covered per
   * second has to grow with height or climbing feels like slowing down, and
   * the reveal radius has to grow with it or climbing shows you a wider view
   * of nothing. Height is the one control that changes the game: low is a
   * walk-through, high is a survey. */

  const ALT_MIN = 45;
  const ALT_START = 260;

  const PITCH_LOW = 80;      // skimming: a lot of horizon, dramatic
  const PITCH_HIGH = 74;     // high up: looking down, a sliver of sky
  const PITCH_MIN = 58;      // limits for the nose-up / nose-down trim
  const PITCH_MAX = 80;
  const TRIM_DOWN = 18;      // degrees of nose-down the mouse can ask for
  const TRIM_UP = 8;         // and of nose-up; the auto pitch already sits near the top

  /* ---------- the jet: an F-16 ----------
   *
   * Since 16/9/2026 (evening) the jet is a named aircraft and its limits are
   * the F-16's, the public figures: a service ceiling of 50,000 ft (15,240 m);
   * Mach 1.2 at sea level, where the airframe's dynamic-pressure limit is what
   * stops it, and Mach 2.05 up high, where the intake does; 50,000 ft/min
   * (254 m/s) of climb; and a 9 g limit, which at these speeds is what sets
   * the turn rate, not the stick. The engine (F110-GE-129) gives 76 kN dry
   * and 129 kN in afterburner for some 12 t of aeroplane, 6 and 11 m/s² of
   * push; here they are a third more, so that going supersonic from a
   * standstill is half a minute of held button rather than a full one.
   *
   * The speed of sound falls with height (ISA: 340 m/s at sea level, 295
   * above 11 km), so Mach 1 is 1,225 km/h over the rooftops and 1,062 at the
   * ceiling; the Mach number on the HUD is against the local value, and the
   * boom is where that reads one.
   *
   * What is not the F-16's is the speed floor. A real one stalls below about
   * 250 km/h; this one slows to a hover when the button is let go, because
   * the mode exists to find shortcuts on the ground and a thing that cannot
   * stop cannot look. So it is an F-16 from the speed of a car upwards and a
   * helicopter below that. The braking is compressed too: chopped to idle at
   * Mach 1.2 a real F-16 takes over a minute to get subsonic, this one about
   * twenty seconds, which is already a long time to be going somewhere you
   * did not mean to.
   *
   * The first version of this mode had a cruise of 421 km/h at 260 m and it
   * was three times too fast: the whole four kilometres of the moshava in ten
   * seconds, over open fields before anything had a chance to light up. It
   * survived testing because of the clamp on `dt` below - a headless browser
   * drawing five frames a second ran every test flight at a third of real
   * time. A flight model has to be checked against the clock, not against how
   * far it got in a test. The F-16 is faster still, on purpose this time, and
   * the throttle is squared below the detent so that the bottom of its travel
   * is still a walking pace over the rooftops. */
  const ALT_MAX = 15240;     // 50,000 ft, the service ceiling
  const ALT_SURVEY = 1400;   // the view is fully tilted down by here; above it, the picture only shrinks
  const ALT_TROPO = 11000;   // ISA tropopause: the speed of sound stops falling here
  const ALT_FAST = 12000;    // where the top speed reaches MACH_HI
  const MACH_SL = 1.2;       // top speed at sea level, in afterburner
  const MACH_HI = 2.05;      // and at ALT_FAST and above
  const MACH_MIL_SL = 0.95;  // the most the dry engine gives at sea level
  const MACH_MIL_HI = 1.1;   // and up high
  const MIL = 0.66;          // throttle position of the military-power detent: past it is afterburner
  const A_MIL = 8;           // m/s² of push, dry (real: 6)
  const A_AB = 15;           // and in afterburner (real: 11)
  const BRAKE_0 = 12;        // m/s² of slowing at idle, plus
  const BRAKE_V = 10;        // this much more times (speed / top)²: the drag
  const SPEED_K = 2.2;       // how the speed settles on what the throttle asks, per second, inside the push and brake limits
  const THR_UP = 2.0;        // seconds of button held from idle to full throttle
  const THR_DOWN = 3.5;      // seconds from full throttle back to idle once released
  const TRANS_W = 0.05;      // the transonic band is Mach 1 ± this: buffet, and drag the burner has to push through
  const TRANS_DRAG = 0.5;    // the share of the push lost in the middle of the band
  const CLIMB_MAX = 254;     // m/s: 50,000 ft/min
  const DIVE_MAX = 400;      // a dive is not a climb
  const G_MAX = 9;

  const YAW_RATE = 70;       // degrees per second with the mouse at the edge
  const YAW_ACCEL = 5.0;
  const DEAD = 0.09;         // the middle of the screen where the mouse asks nothing
  const PIXEL_CAP = 1.5;     // device pixels per CSS pixel the map is allowed while flying

  const ROLL_RATE = 150;     // degrees per second with A or D held: a full roll in 2.4 s
  const ROLL_ACCEL = 6;
  const BANK_MAX = 22;       // how far a plain mouse turn banks the picture
  const BANK_TURN = 48;      // degrees per second of turn that a 90-degree bank buys
  const LEVEL_K = 2.6;       // how quickly the wings level once A and D are released
  const SINK_K = 0.08;       // banked over, the wings hold less: fraction of altitude lost per second, inverted

  const CLIMB_K = 0.85;      // fraction of current altitude gained per second, up to CLIMB_MAX

  /* ---------- the balloon ----------
   *
   * Numbers from a real one, then compressed. Daidzic (Aviation 25:3, 2021)
   * works a 3,000 m³ AX8-class balloon through: 800 kg gross, 18 m across,
   * 254 m² of drag area, C_D 0.5 going up and 0.9 coming down mouth-first,
   * 7.5 kg of lift for every degree above 90 °C, 3.4 m/s the best climb and
   * 8 m/s the terminal fall of a cold envelope. The FAA Balloon Flying
   * Handbook (ch. 7) gives the feel: a standard burn is four seconds, level
   * flight is one of those every 25 to 40 seconds, and the balloon answers a
   * burn 6 to 15 seconds after it, because the air inside has to circulate
   * before it is lift. The whole craft of a pilot is burning ahead of what
   * they want and knowing when to stop so the momentum carries them there.
   *
   * What is kept is the shape of all of that: heat goes through a plume
   * before it is envelope heat, lift is heat above the level-flight excess,
   * the envelope has inertia and drag, and the burner is a rhythm and not a
   * lever. What is compressed, about threefold, is the heating, the cooling
   * and the vertical speeds, so the rooftop-to-survey range is a minute and
   * not seven. The wind is the one lie. A real balloon at 260 m makes
   * 15 km/h; this one makes 68, because four kilometres of moshava at a
   * walking pace is a nap. It keeps the one rule of wind that matters here,
   * that higher is faster, which is how a balloon pilot steers at all. */

  const BAL = {
    ALT_MIN: 40,
    ALT_MAX: 1400,         // where the air is too thin to hold more, for this envelope
    ALT_START: 90,
    PITCH_LOW: 76,         // near the ground: horizon, and a lot of it
    PITCH_HIGH: 68,        // high up: more of the ground beneath you
    PITCH_MIN: 50,
    TRIM_DOWN: 22,         // W leans you out over the edge of the basket
    TRIM_UP: 6,
    DT_EQ: 80,             // K above ambient that just carries the load: level flight
    DT_MAX: 130,           // the fabric's limit; past it the burner adds nothing
    DT_FLOOR: 62,          // the least a grounded envelope cools to, so a relaunch is a long burn and not an afternoon
    BURN_K: 6,             // K per second with the burner open
    VENT_K: 7,             // K per second with the parachute valve open
    COOL_T: 220,           // seconds for the heat to fall to 1/e of itself
    MIX_T: 3,              // the plume becomes envelope heat over this long: the lag
    LIFT_K: 73.6,          // N per K: 7.5 kg per degree
    MASS: 3000,            // kg, inertial: structure, the hot air, and the outside air dragged along
    DRAG_UP: 22,           // N per (m/s)², envelope rising
    DRAG_DOWN: 40,         // and falling, mouth first
    CEIL_FADE: 150,        // m below the ceiling over which the lift thins out
    WIND_BASE: 6,          // m/s: the wind is this plus WIND_K per metre of height,
    WIND_K: 0.05,          // held between WIND_MIN and WIND_MAX
    WIND_MIN: 7,
    WIND_MAX: 28,
    RIDE_IDLE: 0.32,       // the wind never lets go: the share of it you drift at with nothing pressed
    RIDE_UP: 2,            // seconds to catch the full wind with the button down
    RIDE_DOWN: 10,         // and to lose it again once released
    SPEED_T: 2,            // the basket's own lag behind the wind
    DRIFT_T: 2.0,          // how long the drift takes to come round behind the basket
    YAW_RATE: 26,          // degrees per second with the mouse at the edge: rotation vents, not a rudder
    YAW_T: 1.2,
    SWAY_W: 2 * Math.PI / 7,   // a seven-second pendulum: the basket under the envelope's centre
    SWAY_Z: 0.12,          // lightly damped, three or four swings before it settles
    SWAY_GAIN: 0.6,        // degrees of lean per m/s² of the wind pulling on the envelope
    SWAY_MAX: 6,
    LAUNCH: 2.5,           // seconds past the take-off that the burner is held for you
    GLANCE: 2.5            // degrees the picture lifts while you look up at the flame; the rig lifts far more (balloon.js)
  };

  /* ---------- the jet bike ----------
   *
   * The flight model and its numbers are fable's and live in bike.js
   * (Bike.TUNE). What is here is the seam between that world and this one:
   * the camera, and what the map can and cannot do for it.
   *
   * The map cannot look up. MapLibre's pitch runs from straight down to a
   * few degrees under the horizon, so a camera that follows a climbing bike
   * is raised to keep its target beneath it (bike.js, camDip) and its pitch
   * is clamped here as a last resort. And the map cannot roll, so the roll
   * is CSS, as for the jet - but a chase camera does not roll with what it
   * chases; it leans a little, and the bike is seen banking in front of it.
   * The lean is a share of the bank, capped, and the map hangs past the
   * screen by exactly enough to cover that cap (fitFrame). The rider's-eye
   * camera (C) rolls fully, and gets the jet's diagonal square instead.
   *
   * The field of view is wider than the jet's 32 degrees, because a chase
   * camera ten metres behind a three-metre motorcycle needs the room and
   * the speed is felt at the edges. fable uses 68 and more; MapLibre 4 caps
   * the container's field at 60, and the container is larger than the
   * window, so 42 is what the window can be given (see fitFrame). */
  const BIKE = {
    VFOV: 42,              // degrees, vertical, in the window
    ROLL_K: 0.3,           // the picture leans by this share of the bike's bank
    ROLL_MAX: 16,          // and never more than this, degrees; fitFrame covers exactly this
    ROLL_T: 0.18,          // seconds for the lean to follow the bank
    PITCH_MIN: 12,         // the map's camera, degrees from straight down
    PITCH_MAX: 82,
    ZOOM_MAX: 24,          // the ground under a parked bike is zoom 22 and a half
    CARD_W: 12,            // metres: the floor for a photo's width at the bike's heights
    CARD_H: 8,             // and for how high it hangs
    RUSH_V: 45,            // m/s at which the speed streaks are fully there
    MSG_MS: 2400           // how long a message stays on the screen
  };

  /* ---------- the hawk ----------
   *
   * The second version (9/12/2026, the same day as the first). The first was
   * a sparrowhawk, the bird the word נץ names, and Ori's verdict on flying it
   * was "almost a hummingbird": small wings beating fast is not what anybody
   * means by being a hawk. What was wanted was to soar, on big wings, and to
   * stoop on prey. So it is Bonelli's eagle now, עיט ניצי, and its numbers
   * are a soaring eagle's. It glides at 47 km/h losing seventy centimetres a
   * second, one metre down for eighteen along, which from a hundred and
   * fifty metres is the whole moshava without a beat. It beats twice a
   * second, deep and slow, and would rather not: a big bird climbs on rising
   * air, and the wings tire in twenty seconds.
   *
   * It turns by banking, slowly into the bank and slowly out, and the turn
   * is the bank's: g times the tangent of the bank over the speed. Speed and
   * height are one account: what the stoop buys is spent on the way back up.
   *
   * The rising air is the one invention. Real thermals stand where the
   * ground is warmest; these are sown on a grid, fixed for the flight. They
   * are found the way a soaring bird finds them, by the eye and by the
   * feel: a faint shimmer on the ground under each, and the variometer.
   *
   * And there is something to hunt. Hares, partridges and pigeons are out in
   * the open ground around you, too small to see from soaring height with
   * the whole eye. Z, or the right button, is the fovea: the field of view
   * closes to a third, and what moves down there glints. Then ↓ folds the
   * wings. In the stoop you fall along your own line of sight, so the middle
   * of the screen is where you will arrive, and the mouse puts it on the
   * prey. Arrive on it and it is caught, and a meal is strength in the
   * wings; miss, and the eagle pulls out by itself a wing's length over the
   * ground, with all that speed to turn back into height. Loiter low over
   * prey instead of stooping, and it sees you and is gone. */
  const HAWK = {
    ALT_MIN: 2.2,          // metres of eye over open ground at the lowest: skimming
    ALT_START: 150,
    ALT_MAX: 1200,
    PITCH_LOW: 82,         // skimming: nearly all horizon
    PITCH_HIGH: 70,        // high: more of the ground
    PITCH_SURVEY: 500,     // the height by which the view has tilted all the way down
    PITCH_MIN: 16,
    PITCH_MAX: 84,
    V_GLIDE: 13,           // m/s
    V_FLAP: 17,
    V_STOOP: 46,           // 165 km/h; a Bonelli's eagle has been clocked faster
    SINK: 0.7,             // m/s lost in a level glide
    CLIMB: 2.3,            // m/s gained beating
    ZOOM_K: 0.5,           // share of the speed above the glide's that turns back into climb, per second
    BANK_MAX: 50,          // degrees
    BANK_T: 0.6,           // seconds for the bank to follow the stick: a big bird rolls with weight
    CAM_BANK: 0.6,         // the share of the bank the picture takes; the rest is seen on the bird
    TIRE: 20,              // seconds of beating that empty the wings
    REST: 12,              // and of gliding that fill them again
    LOOK_UP: 5,            // degrees the eyes lift with the cursor above the middle
    LOOK_DOWN: 24,         // and drop with it below
    STOOP_LOOK: 34,        // in a stoop you look where you are falling
    ZOOM_FOV: 11,          // degrees: the fovea, against VFOV for the whole eye
    ZOOM_T: 0.22,
    THERMAL: 3.6,          // m/s, the strongest lift
    CELL: 300,             // metres between the places a thermal may stand
    PULL_OUT: 3.2,         // metres over the ground at which a stoop that has not struck is pulled out of
    STRIKE_R: 9,           // metres from the prey that still count as on it
    PREY: 6,               // how many are out there at a time
    PREY_NEAR: 220,        // metres: they are put down between this
    PREY_FAR: 750,         // and this from you
    PREY_GONE: 1300,       // and forgotten past this
    ALARM_R: 55,           // metres: prey sees a bird this near,
    ALARM_H: 45,           // this low,
    ALARM_V: 22,           // and slower than this (m/s); a stoop arrives before it is seen
    PERCH: 0.5,            // metres from the feet to the eye, standing
    LAUNCH: 1.6,           // seconds of beating done for you after take-off
    ZOOM_MAX: 24
  };

  /* ---------- the luck dragon ----------
   *
   * Falkor, of The NeverEnding Story (Ori, 9/12/2026; falkor.js draws him).
   * He does not fly by any rule an aircraft knows. He has no wings and no
   * engine and nothing to stall: he swims, and where his head goes the
   * thirteen metres of him follow. So the flight is the simplest one here
   * and has no failure in it. The stick turns his head and lifts or lowers
   * it, he goes at the pace he likes unless he is asked for more, and he
   * cannot be flown into anything: a luck dragon is lucky, and the ground
   * and the roofs slide away under him at the height of a house however
   * hard he is pointed at them. That is the film's own flight, down a
   * street at window height with the whole of him rippling behind.
   *
   * 80 km/h is his amble and 170 his gallop. He turns as a long animal
   * turns, wide and unhurried, more tightly when he is slow. */
  const FALKOR = {
    ALT_MIN: 6,            // metres over the ground or the roof under him: luck holds him here
    EASE_H: 30,            // and begins to lift his nose this far above that
    ALT_START: 110,
    ALT_MAX: 3000,
    PITCH_LOW: 82,
    PITCH_HIGH: 70,
    PITCH_SURVEY: 700,
    PITCH_MIN: 44,
    PITCH_MAX: 84,
    V_CRUISE: 22,          // m/s
    V_FAST: 47,
    ACC: 7,                // m/s² going,
    DEC: 4,                // and easing back
    YAW: 30,               // degrees a second with the stick hard over, at the amble
    BANK_K: 1.25,          // degrees of lean for each degree a second of turn,
    BANK_MAX: 36,
    BANK_T: 0.5,
    CAM_BANK: 0.55,        // the share of the lean the picture takes
    CLIMB: 34,             // degrees: as steeply as he goes up or down
    GAMMA_T: 0.55,         // seconds for him to come round to what is asked
    LOOK_K: 0.6,           // the eyes follow the climb by this share of it
    LAUNCH: 1.2,
    ZOOM_MAX: 24
  };

  const REVEAL_K = 5.0;      // reveal radius = altitude * this
  const REVEAL_MIN = 420;
  const REVEAL_MAX = 3000;
  const PHOTO_K = 4.0;
  const PHOTO_MIN = 340;
  const PHOTO_MAX = 2400;

  const MAX_CARDS = 8;       // floating photos on screen at once
  const MAX_CHIPS = 5;       // trail names on screen at once
  const MAX_CHIPS_TRAILS = 12;   // and in the trails view, where the names are the point
  const MAX_LINES = 40;      // trails fed to the glow source

  const CARD_MIN_PX = 44;
  const CARD_MAX_VH = 0.42;
  const CHIP_MIN_PX = 11;
  const CHIP_MAX_PX = 30;

  const HOVER_MS = 120;      // how long the cursor rests on a photo before the stick lets go
  const ARM_T = 1.4;         // seconds for a freshly taken stick to reach full authority
  const INTRO_MOVE = 60;     // pixels of mouse travel that put the take-off card away
  const BAND_H = 600;        // height of the sky gradient, in css; must match .fly-band

  /* The vertical field of view the viewer actually sees, in degrees. The map
   * container is larger than the screen (see `fitFrame`), so the field of
   * view handed to MapLibre is wider than this; what is held constant is the
   * picture in the window. */
  const VFOV = 32;

  const RAD = Math.PI / 180;
  const M_PER_DEG_LAT = 111320;

  /* ---------- state ---------- */

  let on = false;
  let flying = false;        // false during the take-off ease, true after
  let raf = null;
  let last = 0;
  let tick = 0;              // seconds until the next reveal recompute
  let frame = 0;

  const keys = new Set();
  let pos = { lat: 0, lng: 0 };
  let alt = ALT_START;
  let bearing = 0;
  let speed = 0;
  let throttle = 0;          // 0..1, driven by the mouse button
  let hold = false;          // the mouse button is down over open ground
  let yaw = 0;               // current turn rate, degrees/second
  let bank = 0;              // right wing down is positive; the picture is rotated by minus this
  let bankRate = 0;
  let pitchTrim = 0;         // nose up or down, from the mouse, on top of the auto pitch
  let burn = 0;              // afterburner, 0..1, eased for the sound and the glow
  let mach = 0;              // speed over the local speed of sound
  let gee = 1;               // the load in the turn, for the HUD
  let buffet = 0;            // 0..1 through the transonic band: the shake
  let sonic = false;         // past Mach 1, with a little hysteresis so it does not flicker
  let booms = 0;             // how many times the barrier has been crossed this flight, for the tests
  let shook = false;         // last frame shook the picture, so this one has to set it straight

  const mouse = { nx: 0, ny: 0, px: 0, py: 0, in: false };   // stick position, -1..1 from the middle, and the last pixel
  const hover = { hud: false, card: null, since: 0 };
  /* The stick is taken, not simply held. Whenever the mouse has been busy
   * being a mouse - reading the help, closing a picture, coming back into the
   * window - it is wherever that left it, and a stick that engages there at
   * full strength throws the aircraft into a turn nobody asked for. So it
   * engages on the first movement after that, and its authority comes in
   * over ARM_T seconds from nothing: a cursor left at the edge gives a turn
   * that grows, which is seen and corrected, rather than a lurch.
   *
   * Until 16/9/2026 (night) it engaged only when the cursor passed through
   * the ring in the middle of the screen, and the take-off card blocked it
   * for its nine seconds. Ori flew it and reported "the mouse does not turn
   * at first, then after a while it does, and it is not clear what makes
   * the difference". Both were deliberate and neither explained itself,
   * which for a control is the same as a bug. Now the card goes on the
   * first real movement of the mouse (it is one press of ? away), and the
   * ring is only the dead zone drawn. */
  let armed = false;
  let stickGain = 0;         // 0..1, the authority of a freshly taken stick
  let introMoved = 0;        // pixels of mouse travel since the take-off card appeared

  /* The F-16 since 26/11/2026: an aeroplane and a cockpit (f16_core.js,
   * f16_pit.js), where until then it was a camera with a HUD drawn on it.
   * `ac` is the flight; `pit` the cockpit's scene; `look` where the head is
   * turned, radians, and `lookWant` where the hand has asked it to go; `cam`
   * the map's camera as last set, which is the pilot's eye. */
  const JET = {
    VFOV: 60,              // degrees, top to bottom of the window: a simulator's, not a telephoto's
    VFOV_HUD: 42,          // with the cockpit put away (C)
    VFOV_ZOOM: 28,         // with Z held, to read a dial or a rooftop
    ALT_START: 760,        // metres: 2,500 ft, high enough to make a mistake in
    V_START: 185,          // m/s: 360 knots
    EYE: 2.3,              // metres from the wheels to the pilot's eye
    LOOK_YAW: 150, LOOK_UP: 75, LOOK_DOWN: 65,
    SUN: [-0.50, 0.64, 0.58]   // the direction to the sun: south-west, mid-afternoon
  };
  const jt = {
    ac: null, pit: null, canvas: null,
    look: { yaw: 0, pitch: 0 }, lookWant: { yaw: 0, pitch: 0 }, lookHold: false,
    fov: 60, zoom: false, mode: 'pit', hold: false,
    kx: 0, ky: 0, rud: 0, maxG: 1, gInt: 0, shake: 0, pull: false, config: false,
    cam: { bearing: 0, pitch: 80, roll: 0, f: [0, 0, -1], u: [0, 1, 0], r: [1, 0, 0] }, crashAt: 0, drawn: false, saved: null, state: null
  };
  // A phone's screen is too small for a panel of dials to be more than a
  // texture, so there the cockpit starts put away; the choice is kept.
  try {
    const m = localStorage.getItem('dk.fly.pit');
    jt.mode = m === 'hud' || m === 'pit' ? m : (matchMedia('(pointer: coarse)').matches ? 'hud' : 'pit');
  } catch (_) { /* fine */ }
  let elGloc = null;

  let canRoll = false;       // fine pointer: a keyboard and a mouse are here
  let ox = 0, oy = 0;        // how far the map hangs past the screen, pixels
  let focal = 1.5;           // camera distance in container heights, see fitFrame

  let world = [];            // every item near enough to ever matter
  let shots = [];            // every photo, placed on the ground
  let seen = new Map();      // item id -> when it came into range, for the pulse
  let near = [];             // last reveal result, reused between recomputes
  let nearest = null;        // the closest revealed item, for Enter
  let paused = false;        // a photo is open full-size
  let gal = null;            // the open gallery: { owner, list, i }

  let touchHold = false;     // a finger is on the screen: the touch throttle
  let touchBurn = false;     // balloon, touch: the finger has been dragged down, the burner is open
  let touchVent = false;     // and up, the valve is open

  /* Which aircraft. Chosen outside the mode, on the small button beside the
   * flight button, and kept between visits; read at take-off and fixed for
   * the flight. The balloon is the one a first visit gets (Ori's call,
   * 16/9/2026): it is the gentler introduction to the place, and the jet is
   * there on the small button for whoever wants it. index.html and its
   * titles start from the same choice. */
  const KEY_CRAFT = 'dk.fly.craft';
  const CRAFTS = ['balloon', 'jet', 'bike', 'hawk', 'falkor'];   // the bikes and the car are all 'bike': see PICKS
  /* Not in the phone app (Ori, 31/12/2026): he is a character out of a film,
   * and an app store may turn an app down for that. On the site he flies on. */
  const noFalkor = Native.isApp;
  let craft = 'balloon';
  try { const c = localStorage.getItem(KEY_CRAFT); if (CRAFTS.includes(c) && !(c === 'falkor' && noFalkor)) craft = c; } catch (_) { /* private mode */ }

  /* The bike's state outside the physics: the scene it is drawn in, the
   * camera's lean, the pose the map was last asked for, the messages. The
   * rig is made on the first bike flight and kept. */
  const bk = {
    rig: null, canvas: null,
    rigs: {}, canvases: {},  // one of each per model: every bike has its own three.js and WebGL context
    model: 'hog',            // which bike: 'hog' (the first one, the default) or 'f5' (FÖHN's, by choice)
    cam: 0,                  // 0 chase, 1 the rider's eyes; kept between flights
    lever: 0,                // the throttle lever, 0..1; the engine gets its square
    grip: false,             // the lever was last raised by the mouse button, which lets it go
    camRoll: 0,              // the picture's lean, degrees, eased towards its share of the bank
    want: { x: 0, y: 0, z: 0, dx: 0, dy: 0, dz: 1, roll: 0 },   // where the chase camera wants to be
    pose: null,              // { center, zoom, bearing, pitch } last handed to the map
    crashes: 0,              // this flight, for the tests
    msg: '', msgUntil: 0     // what the message line says, and until when
  };
  /* Two bikes share the bike's place on the craft button. The FLYING HOG
   * (bike.js, from fable) was the first, on 18/9/2026, and is the one a
   * visitor gets. The F-5 is FÖHN's (f5.js): no wheels, no wings, flown by
   * its computer, and only for whoever asks for it (Ori, 20/11/2026): the
   * round ⇄ button beside the view button (and N) swaps the two where the bike
   * stands, and the choice is remembered. `?bike=f5` in the address asks
   * for the new one outright. */
  const KEY_MODEL = 'dk.bikeModel.v2';   // v1 was written while the F-5 was the default
  /* And since 25/11/2026 a third thing stands where the bikes stand: the
   * flying car (car.js). It is a model here because everything about how
   * it is held is a bike's - a rig on a canvas, a chase camera, fable's
   * keys. It is not one of the two the ⇄ button swaps between; it is chosen
   * where every aircraft is chosen, on the map (see PICKS). */
  const MODELS = ['f5', 'hog', 'car'];
  const BIKES = ['f5', 'hog'];
  try { const m = localStorage.getItem(KEY_MODEL); if (MODELS.includes(m)) bk.model = m; } catch (_) { /* private mode */ }
  { const m = new URLSearchParams(location.search).get('bike'); if (MODELS.includes(m)) bk.model = m; }

  /* What the picker on the map offers (Ori, 25/11/2026: "when you press the
   * button, you simply choose the aircraft you will fly"). Five things to
   * the visitor, three aircraft and a model to this file: the two bikes and
   * the car are all `craft === 'bike'`. The ids are what the address bar
   * says (craft=...); 'bike' stays the first bike's, as it was while there
   * was one. */
  const PICKS = [
    { id: 'balloon', craft: 'balloon', name: 'כדור פורח' },
    { id: 'jet', craft: 'jet', name: 'מטוס קרב F-16' },
    { id: 'bike', craft: 'bike', model: 'hog', name: 'אופנוע סילון' },
    { id: 'f5', craft: 'bike', model: 'f5', name: 'אופנוע F-5' },
    { id: 'car', craft: 'bike', model: 'car', name: 'מכונית מעופפת' },
    { id: 'hawk', craft: 'hawk', name: 'נץ' },
    { id: 'falkor', craft: 'falkor', name: 'פאלקור, דרקון המזל' }
  ].filter((p) => p.craft !== 'falkor' || !noFalkor);
  const pickOf = (c, m) => (c === 'bike' ? (m === 'f5' ? 'f5' : m === 'car' ? 'car' : 'bike') : c);
  const bikeLib = (m = bk.model) => (m === 'f5' ? Bike5 : m === 'car' ? CarFly : Bike);

  const tb = {               // the touch controls, fable's: a joystick and hold buttons
    steer: 0, pitch: 0,
    throttleUp: false, throttleDown: false, collUp: false, collDown: false, boost: false
  };

  /* The balloon's own state. Heat is kelvin above the air outside; the
   * plume is the burner's heat on its way to being the envelope's; the
   * pendulum angles are degrees and their rates degrees per second. */
  const bal = {
    dT: 0, plume: 0, vz: 0,
    drift: 0,                // the bearing the wind carries you on, behind `bearing`
    ride: 0,                 // share of the wind caught, RIDE_IDLE..1
    roll: 0, rollV: 0,       // the basket's swing, side to side
    pit: 0, pitV: 0,         // and fore-and-aft
    pvx: 0, pvy: 0,          // last frame's velocity, for the acceleration the basket feels
    launch: 0,               // seconds of lift-off burn still to go
    burning: false,          // last frame's burner, for the moment it lights
    venting: false,          // the valve line is being pulled, for the rig to show
    t: 0,                    // flight seconds, the clock the turbulence runs on
    seed: []                 // phases for the turbulence channels, drawn at take-off
  };

  /* The balloon as a thing you can see: balloon.js draws the basket, the
   * burner and the envelope on a canvas of its own over the map. Made on the
   * first balloon flight, once three.js has arrived, and kept; until then,
   * and if it never arrives, the flat rim in app.css stands in for it. */
  const br = { rig: null, canvas: null, glance: 0 };

  /* The clear view (Ori, 24/11/2026, the day the basket arrived): "a button
   * that lets you fly the balloon with nothing in the way. This matters
   * too." The basket is what makes it a balloon and it is also a quarter of
   * the picture, and the mode exists to look at the ground. So one button,
   * and B, takes all of it away - the rig, the flat rim that stands in for
   * it, the lift of the eyes to the flame - and puts it back. Kept between
   * visits, like the sound. */
  const KEY_BARE = 'dk.fly.bare';
  let bare = false;
  try { bare = localStorage.getItem(KEY_BARE) === '1'; } catch (_) { /* fine */ }
  let elCab = null;

  /* The hawk's flight, and its picture. `v` is its airspeed along its path
   * and `vz` the part of that which is up; `flap` and `stoop` are eased 0..1,
   * what the wings are doing; `stamina` is how much beating is left in them. */
  const hk = {
    v: 0, vz: 0, flap: 0, stoop: 0, stamina: 1, perched: false, lift: 0,
    bankRate: 0, turn: 0, t: 0, launch: 0, load: 1,
    camBank: 0,                      // what the picture is tilted by: a share of the bank
    zoom: false, zoomK: 0, fov: 0,   // the fovea: asked for, eased 0..1, and the lens it comes to
    beatWas: false,                  // last frame's beat key, for the jump off a perch
    stoopLock: false,                // a stoop was pulled out of for you: the key must be let go before the next
    strike: 0, carry: 0,             // seconds left of the feet thrown forward, and of something held in them
    caught: 0, missed: 0,            // this flight
    lands: 0, told: {}               // for the tests, and the hints already given this flight
  };
  /* What there is to hunt, and the rising air's places on the ground: both
   * are drawn by the map, as two small sources of the flight's own. */
  const prey = { list: [], tick: 0, cell: '', seq: 0 };
  const PREY_KINDS = [
    { name: 'ארנבת', a: 'ארנבת', v: 9 }, { name: 'חוגלה', a: 'חוגלה', v: 7 }, { name: 'יונה', a: 'יונה', v: 8 }
  ];
  const hr = { rig: null, canvas: null };

  /* The luck dragon's flight, and his picture. `gamma` is the angle he is
   * climbing at, radians; `view` is where he is seen from, 0 the air behind
   * him and 1 the rider's seat, and is kept between flights. */
  const fk = { v: 0, gamma: 0, camBank: 0, boost: 0, boostWas: false, t: 0, launch: 0, view: 0, saved: 0 };
  const fr = { rig: null, canvas: null };

  /* Two things the quiet aircraft can turn on, both Ori's of 9/12/2026.
   * The birds are the balloon's company (raptor.js): on unless turned off.
   * The model is the moshava standing up (model3d.js) under the balloon or
   * the hawk, in place of the flat photograph: off unless turned on, because
   * it is three quarters of a megabyte the first time and heavier to draw.
   * Both are kept between visits, like the sound. */
  const KEY_BIRDS = 'dk.fly.birds';
  const KEY_M3D = 'dk.fly.m3d';
  let birds = true;
  let m3d = false;
  try {
    birds = localStorage.getItem(KEY_BIRDS) !== '0';
    m3d = localStorage.getItem(KEY_M3D) === '1';
  } catch (_) { /* fine */ }
  let elBirds = null, el3d = null, elPrey = null, elPreyG = null;
  let flyBase = 1;           // the base map this flight is over: 1 the photograph, or the model's
  let swapping = false;      // between two base maps, mid-flight

  let restore = null;        // what to put back on the way out

  /* What is drawn over the ground, on the button at the top right (Ori,
   * 17/9/2026): the photos are the point of the flight and also the thing
   * that hides the land, and sometimes the land, or the trails through it,
   * is what you came to look at.
   *
   *   normal   the photos, the names of the trails, the trails lit as found
   *   clean    the trails alone, nothing hanging over the ground
   *   trails   no photos, more names, and the trails lit hard
   *
   * 'trails' is there only while there is a trail in the world to light; with
   * the shortcuts layer off the button has two positions. Kept between
   * flights like the aircraft is, and like the sound. */
  const VIEWS = ['normal', 'clean', 'trails'];
  const VIEW_NAME = { normal: 'רגיל', clean: 'נקי', trails: 'שבילים' };
  const VIEW_WHAT = {
    normal: 'תמונות, שמות ושבילים',
    clean: 'רק השבילים, בלי תמונות ושמות',
    trails: 'השבילים מוארים חזק, עם השמות, בלי תמונות'
  };
  const KEY_VIEW = 'dk.fly.view';
  let view = 'normal';
  try { const v = localStorage.getItem(KEY_VIEW); if (VIEWS.includes(v)) view = v; } catch (_) { /* private mode */ }
  let hasTrails = false;     // a line in the world, decided by buildWorld

  const cards = new Map();   // photo key -> element, pooled across frames
  const chips = new Map();   // item id -> element

  let root = null, sky = null, band = null, hazeEl = null, worldEl = null;
  let elAlt = null, elSpeed = null, elName = null, elHint = null, rushEl = null, elThr = null;
  let burnerEl = null, elBurn = null, sndBtn = null, elVsi = null, elVsiG = null;
  let elMach = null, elMachG = null, elG = null, elGG = null, coneEl = null;
  let intro = null, viewer = null, lookBtn = null, elLook = null;
  let elThrMark = null, elLift = null, elLiftFill = null, elLiftMark = null;
  let elFc = null, elFcG = null, elMsg = null, touchEl = null, elModel = null;

  const el = (id) => document.getElementById(id);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const lerp = (a, b, t) => a + (b - a) * t;

  /* ---------- the engine ----------
   *
   * Synthesised, not sampled. A jet is noise shaped by resonance, which is
   * what a filter is, and building it from parts means every knob is live:
   * the body deepens and the hiss rises with speed, and the afterburner is a
   * separate roar that comes in under the throttle key. No file to fetch,
   * nothing to license, and the sound is the flight model's, not a loop
   * played over it.
   *
   * The balloon has its own voice, built the same way and kept on its own
   * bus: a propane burner, which is the only sound a balloon makes. The rest
   * of a balloon flight is silent, famously so - you move with the air, so
   * there is not even wind - and that silence is half of what the burner's
   * roar means when it comes.
   *
   * The bike's voice is fable's (audio.js there), on a third bus: white
   * noise through a low-pass for the rumble and a sawtooth for the turbine
   * whine, both following the total jet power, plus the chuff of a
   * reaction-thruster pulse and the thump of a crash. */

  const Engine = (() => {
    const KEY = 'dk.fly.sound';
    let ctx = null, master = null, n = null, bv = null, kv = null;
    let jetBus = null, balBus = null, bikeBus = null, hawkBus = null, hv = null;
    let mode = 'jet';
    let muted = false;
    try { muted = localStorage.getItem(KEY) === '0'; } catch (_) { /* private mode */ }

    function noise(seconds, brown) {
      const len = Math.floor(ctx.sampleRate * seconds);
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const d = buf.getChannelData(0);
      let b = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        // Brown noise is white noise integrated with a leak, which is the
        // rumble under everything; white on its own is only the hiss.
        if (brown) { b = (b + 0.02 * w) / 1.02; d[i] = b * 3.5; } else d[i] = w;
      }
      return buf;
    }
    const loop = (buf) => {
      const s = ctx.createBufferSource();
      s.buffer = buf; s.loop = true; s.start();
      return s;
    };
    const gain = (v) => { const g = ctx.createGain(); g.gain.value = v; return g; };
    const filter = (type, f, q) => {
      const x = ctx.createBiquadFilter();
      x.type = type; x.frequency.value = f; if (q) x.Q.value = q;
      return x;
    };

    function build() {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return false;
      ctx = new AC();
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -18;
      comp.ratio.value = 6;
      master = gain(0);
      master.connect(comp);
      comp.connect(ctx.destination);
      return true;
    }

    function buildJet() {
      const brown = noise(3, true), white = noise(2, false);
      jetBus = gain(1);
      jetBus.connect(master);
      // The engine's voices go through two more gains. `eng` is the boom's:
      // it pulls them all down at once for the thump. `hush` is the sound
      // barrier's: past Mach 1 the engine is behind you and its sound goes
      // through air that is streaming backwards faster than sound travels,
      // so nothing of it can reach you; what a real pilot still hears is
      // the airframe carrying a remnant, and pilots do say the cockpit goes
      // quiet. The air over the airframe is local and stays, so the hiss
      // is fed past both.
      const eng = gain(1), hush = gain(1);
      eng.connect(hush); hush.connect(jetBus);

      // The body of the turbine: rumble through a low-pass whose cutoff climbs
      // with speed, so spooling up is heard as the sound opening.
      const coreLP = filter('lowpass', 160, 0.8);
      const coreG = gain(0.2);
      loop(brown).connect(coreLP); coreLP.connect(coreG); coreG.connect(eng);

      // Air over the airframe: a band of white noise that is barely there at
      // a hover and most of the sound at top speed.
      const hissBP = filter('bandpass', 2600, 0.5);
      const hissG = gain(0.01);
      loop(white).connect(hissBP); hissBP.connect(hissG); hissG.connect(jetBus);

      // The whine: a sawtooth and a sine an octave up, slightly off, so they
      // beat against each other the way real blades do. Pitch follows speed.
      const whineLP = filter('lowpass', 1500, 1.5);
      const whineG = gain(0.02);
      const o1 = ctx.createOscillator(); o1.type = 'sawtooth'; o1.frequency.value = 70;
      const o2 = ctx.createOscillator(); o2.type = 'sine'; o2.frequency.value = 141;
      o1.connect(whineLP); o2.connect(whineLP);
      whineLP.connect(whineG); whineG.connect(eng);
      o1.start(); o2.start();

      // The afterburner: brown noise driven hard into a soft clipper, kept low,
      // with a slow tremolo so it crackles rather than hums. Silent until W.
      const shaper = ctx.createWaveShaper();
      const curve = new Float32Array(256);
      for (let i = 0; i < 256; i++) curve[i] = Math.tanh(3.2 * (i / 127.5 - 1));
      shaper.curve = curve;
      const burnLP = filter('lowpass', 240, 1.2);
      const burnG = gain(0);
      const trem = gain(1);
      const lfo = ctx.createOscillator(); lfo.type = 'sine'; lfo.frequency.value = 9.5;
      const lfoG = gain(0.35);
      lfo.connect(lfoG); lfoG.connect(trem.gain); lfo.start();
      loop(brown).connect(shaper); shaper.connect(burnLP); burnLP.connect(burnG);
      burnG.connect(trem); trem.connect(eng);

      n = { coreLP, coreG, hissG, o1, o2, whineG, burnG, brown, eng, hush };
    }

    /** The sonic boom. What reaches the ground is an N-wave: a step up in
     *  pressure at the nose shock, a step down at the tail, and for an
     *  aircraft the length of an F-16 the two are a tenth of a second apart,
     *  which is why a boom is heard as two - the "ba-boom" of the films, and
     *  of the coast when the air force is out over the sea. Each step is a
     *  thump with almost nothing above a hundred hertz, and it leaves a
     *  rumble behind it. Built from a burst of the brown noise through a low
     *  pass with a snapped attack, and under it a sine falling through the
     *  bottom of hearing, which is the pressure step itself. Loud, on
     *  purpose, and the engine is pulled down under it for half a second,
     *  because a boom is louder than everything else and the compressor
     *  alone would flatten the two into each other - measured: with the
     *  burner roaring the thump added a fifth to the level and nothing to
     *  the ear.
     *
     *  Strictly the pilot never hears their own: the boom is left behind
     *  with the shock cone. But there is no cockpit around this camera, the
     *  moshava is beneath it, and a barrier crossed in silence would be no
     *  barrier at all. */
    function boom() {
      if (!ctx || muted || !n || mode !== 'jet') return;
      const t0 = ctx.currentTime;
      n.eng.gain.cancelScheduledValues(t0);
      n.eng.gain.setValueAtTime(n.eng.gain.value, t0);
      n.eng.gain.linearRampToValueAtTime(0.08, t0 + 0.015);
      n.eng.gain.setTargetAtTime(1, t0 + 0.3, 0.35);
      for (const [at, amp] of [[0, 1], [0.11, 0.8]]) {
        const t = t0 + at;
        const src = ctx.createBufferSource();
        src.buffer = n.brown;
        src.playbackRate.value = 0.5;
        const lp = filter('lowpass', 110, 0.7);
        const g = gain(0);
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(4 * amp, t + 0.012);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.8);
        src.connect(lp); lp.connect(g); g.connect(jetBus);
        src.start(t); src.stop(t + 0.9);

        const o = ctx.createOscillator();
        o.type = 'sine';
        o.frequency.setValueAtTime(72, t);
        o.frequency.exponentialRampToValueAtTime(26, t + 0.32);
        const og = gain(0);
        og.gain.setValueAtTime(0.0001, t);
        og.gain.exponentialRampToValueAtTime(2.2 * amp, t + 0.01);
        og.gain.exponentialRampToValueAtTime(0.0001, t + 0.55);
        o.connect(og); og.connect(jetBus);
        o.start(t); o.stop(t + 0.6);
      }
    }

    /* The burner. A propane burner is a flame the size of a room, and what
     * it sounds like is a roar with most of its weight a couple of hundred
     * hertz up, a tearing edge above that, and the hiss of the jets over
     * everything; and it flutters, several times a second, which is what
     * says fire and not wind. Loud on purpose. It is the loudest thing in
     * ballooning and the only thing you hear, and pilots time their burns
     * partly by ear. */
    function buildBalloon() {
      const brown = noise(3, true), white = noise(2, false);
      balBus = gain(1);
      balBus.connect(master);

      // The flutter: a gain the three voices pass through, swung by noise
      // low-passed to a few hertz. Its resting value is under one so the
      // swing has room both ways.
      const flick = gain(0.72);
      const flLP = filter('lowpass', 11, 1.2);
      const flG = gain(14);
      loop(white).connect(flLP); flLP.connect(flG); flG.connect(flick.gain);

      // The body of the roar.
      const roarBP = filter('bandpass', 240, 0.5);
      const roarG = gain(3.2);
      loop(brown).connect(roarBP); roarBP.connect(roarG); roarG.connect(flick);

      // The edge, and the jets.
      const midBP = filter('bandpass', 950, 0.6);
      const midG = gain(0.3);
      loop(white).connect(midBP); midBP.connect(midG); midG.connect(flick);
      const hissHP = filter('highpass', 2600, 0.7);
      const hissG = gain(0.07);
      loop(white).connect(hissHP); hissHP.connect(hissG); hissG.connect(flick);

      // The valve: shut until the key opens it, a fast attack and a quick
      // close, and nothing at all in between.
      const out = gain(0);
      flick.connect(out); out.connect(balBus);

      bv = { out };
    }

    /** The whoomp of the valve opening: a pitch that falls through the
     *  bottom of the roar in a third of a second, once per lighting. */
    function ignite() {
      if (!ctx || muted || !bv || mode !== 'balloon') return;
      const t = ctx.currentTime;
      const o = ctx.createOscillator();
      o.type = 'sine';
      o.frequency.setValueAtTime(150, t);
      o.frequency.exponentialRampToValueAtTime(36, t + 0.35);
      const g = gain(0);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.6, t + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.5);
      o.connect(g); g.connect(balBus);
      o.start(t); o.stop(t + 0.55);
    }

    /* The bike: a turbojet the size of a barrel, a metre under the saddle.
     * fable's two voices - looped white noise through a low-pass whose
     * cutoff opens with the power, and a sawtooth whine whose pitch climbs
     * with it - with the rumble given a little more weight here, because it
     * arrives through the master and the compressor the other two share. */
    function buildBikeVoice() {
      const white = noise(2, false);
      bikeBus = gain(1);
      bikeBus.connect(master);
      const lp = filter('lowpass', 300);
      const g = gain(0);
      loop(white).connect(lp); lp.connect(g); g.connect(bikeBus);
      const osc = ctx.createOscillator(); osc.type = 'sawtooth'; osc.frequency.value = 90;
      const wg = gain(0);
      osc.connect(wg); wg.connect(bikeBus); osc.start();
      kv = { lp, g, osc, wg };
    }

    /** RCS pulse: a short pressurized-gas chuff (fable). */
    function pulse() {
      if (!ctx || muted || !bikeBus || mode !== 'bike') return;
      const t = ctx.currentTime, dur = 0.16;
      const buf = ctx.createBuffer(1, Math.floor(dur * ctx.sampleRate), ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const f = filter('bandpass', 1900, 0.8);
      const g = gain(0);
      g.gain.setValueAtTime(0.5, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + dur);
      src.connect(f); f.connect(g); g.connect(bikeBus);
      src.start(t);
    }

    /** The crash: a burst of noise swept down through a low-pass, and a
     *  sub-bass thump under it (fable). */
    function crash() {
      const bus = mode === 'jet' ? jetBus : bikeBus;
      if (!ctx || muted || !bus || (mode !== 'bike' && mode !== 'jet')) return;
      const t = ctx.currentTime, dur = 1.3;
      const buf = ctx.createBuffer(1, Math.floor(dur * ctx.sampleRate), ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / d.length, 2);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const f = filter('lowpass', 950);
      f.frequency.setValueAtTime(950, t);
      f.frequency.exponentialRampToValueAtTime(55, t + dur);
      const g = gain(0);
      g.gain.setValueAtTime(1.2, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + dur);
      src.connect(f); f.connect(g); g.connect(bus);
      src.start(t);
      const o = ctx.createOscillator();
      o.type = 'sine';
      o.frequency.setValueAtTime(72, t);
      o.frequency.exponentialRampToValueAtTime(34, t + 0.5);
      const og = gain(0);
      og.gain.setValueAtTime(0.8, t);
      og.gain.exponentialRampToValueAtTime(0.001, t + 0.65);
      o.connect(og); og.connect(bus);
      o.start(t); o.stop(t + 0.7);
    }

    /** Every frame of the bike: `power` is the jets' total as a fraction of
     *  full, roughly 0 to 1.6, and `speed` is in m/s. */
    function setBike(power, speed) {
      if (!ctx || muted || !kv) return;
      const t = ctx.currentTime;
      kv.g.gain.setTargetAtTime(0.22 + power * 0.7, t, 0.08);
      kv.lp.frequency.setTargetAtTime(220 + power * 1500 + speed * 8, t, 0.1);
      kv.wg.gain.setTargetAtTime(0.025 + power * 0.1, t, 0.1);
      kv.osc.frequency.setTargetAtTime(85 + power * 150 + speed * 1.2, t, 0.15);
    }

    /* The hawk has no engine. What it hears is the air over its own head, a
     * band of noise that rises and sharpens with speed and is a roar in a
     * stoop; each downstroke of its wings, a soft thump of pushed air; and
     * its own voice. */
    function buildHawk() {
      hawkBus = gain(1);
      hawkBus.connect(master);
      const white = noise(2, false), brown = noise(3, true);
      const bp = filter('bandpass', 700, 0.7);
      const g = gain(0);
      loop(white).connect(bp); bp.connect(g); g.connect(hawkBus);
      const lp = filter('lowpass', 220, 0.6);
      const lg = gain(0);
      loop(brown).connect(lp); lp.connect(lg); lg.connect(hawkBus);
      hv = { bp, g, lg, brown };
    }

    /** Every frame of the hawk: its airspeed in m/s. */
    function setHawk(v) {
      if (!ctx || muted || !hv) return;
      const t = ctx.currentTime;
      const k = clamp((v - 4) / 30, 0, 1);
      hv.g.gain.setTargetAtTime(0.015 + 0.5 * k * k, t, 0.12);
      hv.bp.frequency.setTargetAtTime(420 + 1500 * k, t, 0.15);
      hv.lg.gain.setTargetAtTime(0.03 + 0.3 * k, t, 0.15);
    }

    /** One downstroke. */
    function flap() {
      if (!ctx || muted || !hv || mode !== 'hawk') return;
      const t = ctx.currentTime;
      const src = ctx.createBufferSource();
      src.buffer = hv.brown;
      src.playbackRate.value = 1.6;
      const lp = filter('lowpass', 520, 0.5);
      const g = gain(0);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.75, t + 0.035);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.17);
      src.connect(lp); lp.connect(g); g.connect(hawkBus);
      src.start(t, Math.random() * 2); src.stop(t + 0.2);
    }

    /** A bird's voice. 'kek' is the chatter of a hawk or a kestrel, a run
     *  of short sharp notes; 'mew' is the buzzard's and the kite's, one long
     *  falling whistle, the sound every film puts under an eagle. `vol` sets
     *  how near it is. Heard whatever is being flown: the balloon's birds
     *  call too. */
    function cry(kind = 'kek', vol = 1) {
      if (!ctx || muted) return;
      const t0 = ctx.currentTime + 0.02;
      const out = gain(vol * 0.5);
      out.connect(master);
      const note = (t, f0, f1, dur, wob) => {
        const o = ctx.createOscillator();
        o.type = 'sawtooth';
        o.frequency.setValueAtTime(f0, t);
        o.frequency.exponentialRampToValueAtTime(f1, t + dur);
        if (wob) {
          const l = ctx.createOscillator();
          l.frequency.value = 27;
          const lg = gain(f0 * 0.012);
          l.connect(lg); lg.connect(o.frequency);
          l.start(t); l.stop(t + dur + 0.05);
        }
        const bp = filter('bandpass', (f0 + f1) / 2, 2.2);
        const g = gain(0);
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(0.5, t + Math.min(0.03, dur * 0.2));
        g.gain.setValueAtTime(0.5, t + dur * 0.6);
        g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
        o.connect(bp); bp.connect(g); g.connect(out);
        o.start(t); o.stop(t + dur + 0.05);
      };
      if (kind === 'mew') {
        note(t0, 2350, 1500, 0.85, true);
      } else {
        const n = 5 + Math.floor(Math.random() * 3);
        for (let i = 0; i < n; i++) note(t0 + i * 0.105, 3100 - i * 25, 2500, 0.065, false);
      }
    }

    /** Luck, as a sound: a handful of small bells going up, the way a
     *  music box says that something good has just happened. For the dragon
     *  when he is asked to go. */
    function chime() {
      if (!ctx || muted) return;
      const t0 = ctx.currentTime + 0.01;
      const out = gain(0.22);
      out.connect(master);
      [1318.5, 1568, 1975.5, 2637, 3136].forEach((f, i) => {
        const t = t0 + i * 0.07;
        const o = ctx.createOscillator();
        o.type = 'sine';
        o.frequency.value = f;
        const g = gain(0);
        g.gain.setValueAtTime(0.0001, t);
        g.gain.exponentialRampToValueAtTime(0.6, t + 0.01);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.9);
        o.connect(g); g.connect(out);
        o.start(t); o.stop(t + 1);
      });
    }

    /** Which aircraft the next start() is for. */
    function setMode(m) { mode = m; }

    /** Start, or resume. Must be called from a user gesture the first time:
     *  browsers refuse to make a sound a page asked for on its own. */
    function start() {
      if (muted) return;
      if (!ctx && !build()) return;
      // Each aircraft's voices are built the first time it is flown and kept;
      // the buses decide which one is heard.
      if (mode === 'jet' && !n) buildJet();
      if (mode === 'balloon' && !bv) buildBalloon();
      if (mode === 'bike' && !kv) buildBikeVoice();
      // The dragon is as quiet as the hawk: the same air over the ears.
      if ((mode === 'hawk' || mode === 'falkor') && !hv) buildHawk();
      if (hawkBus) hawkBus.gain.value = mode === 'hawk' || mode === 'falkor' ? 1 : 0;
      if (jetBus) jetBus.gain.value = mode === 'jet' ? 1 : 0;
      if (balBus) balBus.gain.value = mode === 'balloon' ? 1 : 0;
      if (bikeBus) bikeBus.gain.value = mode === 'bike' ? 1 : 0;
      if (bv) bv.out.gain.value = 0;
      if (ctx.state === 'suspended') ctx.resume().catch(() => {});
      master.gain.cancelScheduledValues(ctx.currentTime);
      master.gain.setTargetAtTime(0.55, ctx.currentTime, 0.4);
    }

    function poke() {
      if (ctx && ctx.state === 'suspended' && !muted) ctx.resume().catch(() => {});
    }

    function stop() {
      if (!ctx) return;
      master.gain.cancelScheduledValues(ctx.currentTime);
      master.gain.setTargetAtTime(0, ctx.currentTime, 0.25);
      // Suspend once the fade is over, so a page with the mode closed is not
      // still running a synthesiser into silence.
      setTimeout(() => { if (ctx && master.gain.value < 0.01) ctx.suspend().catch(() => {}); }, 900);
    }

    /** Every frame. For the jet, `s` is speed as a fraction of top speed,
     *  `b` the afterburner and `quiet` whether the sound barrier is behind
     *  you; for the balloon only `b` matters, the burner, open or shut. */
    function set(s, b, quiet) {
      if (!ctx || muted) return;
      const t = ctx.currentTime;
      if (mode === 'balloon') {
        if (bv) bv.out.gain.setTargetAtTime(b > 0.5 ? 1 : 0, t, b > 0.5 ? 0.035 : 0.09);
        return;
      }
      if (!n) return;
      s = clamp(s, 0, 1);
      n.coreLP.frequency.setTargetAtTime(150 + 950 * s, t, 0.1);
      n.coreG.gain.setTargetAtTime(0.2 + 0.4 * s, t, 0.1);
      n.hissG.gain.setTargetAtTime(0.01 + 0.2 * s * s, t, 0.1);
      const f = 70 + 330 * s;
      n.o1.frequency.setTargetAtTime(f, t, 0.15);
      n.o2.frequency.setTargetAtTime(f * 2.02, t, 0.15);
      n.whineG.gain.setTargetAtTime(0.015 + 0.05 * s, t, 0.1);
      n.burnG.gain.setTargetAtTime(0.65 * b, t, b ? 0.12 : 0.3);
      // Out through the barrier the engine is left behind over half a
      // second; back through it, it catches up a little faster.
      n.hush.gain.setTargetAtTime(quiet ? 0.07 : 1, t, quiet ? 0.5 : 0.35);
    }

    function toggle() {
      muted = !muted;
      try { localStorage.setItem(KEY, muted ? '0' : '1'); } catch (_) { /* fine */ }
      if (muted) stop(); else start();
      return !muted;
    }

    return { start, stop, set, setBike, setHawk, flap, cry, chime, pulse, crash, poke, toggle, setMode, ignite, boom, isOn: () => !muted };
  })();

  /* ---------- geometry ---------- */

  /** Where you end up going `m` metres on `brg` from a point. Equirectangular,
   *  which over the few kilometres a flight covers is exact to centimetres. */
  function destination(lat, lng, brg, m) {
    const dN = m * Math.cos(brg * RAD);
    const dE = m * Math.sin(brg * RAD);
    return {
      lat: lat + dN / M_PER_DEG_LAT,
      lng: lng + dE / (M_PER_DEG_LAT * Math.cos(lat * RAD))
    };
  }

  const angleDiff = (a, b) => {
    let d = (a - b) % 360;
    if (d > 180) d -= 360;
    if (d < -180) d += 360;
    return d;
  };

  /** The zoom that puts the camera exactly `alt` metres above the ground.
   *
   *  MapLibre holds the camera `focal * height` pixels from the centre point,
   *  along the view axis; the vertical leg of that is `cos(pitch)` of it. So
   *  the metres-per-pixel we need is alt / (that leg), and the zoom is what
   *  gives that scale at this latitude. Inverting the projection like this,
   *  rather than picking zooms by eye, is what lets the altitude readout mean
   *  something and the photos size themselves in real metres. */
  function zoomFor(a, pitch, lat) {
    const h = map.getContainer().clientHeight || 800;
    const mpp = a / (focal * h * Math.cos(pitch * RAD));
    const worldPx = 40075016.686 * Math.cos(lat * RAD) / mpp;
    // The bike parks three metres over the ground, which is past zoom 22;
    // enter() raises the map's ceiling to match.
    return clamp(Math.log2(worldPx / 512), 1, craft === 'bike' ? BIKE.ZOOM_MAX : 22);
  }

  /** The inverse: where the map's camera is, in the bike's frame of the
   *  world (x east, y up, z south, metres), and the unit direction it looks
   *  along, from the map's own centre, zoom, pitch and bearing. Exact to
   *  the pixel, because it undoes zoomFor and the centre-ahead step with the
   *  same focal and the same container height. */
  function mapCamera() {
    const c = map.getCenter();
    const pitch = map.getPitch(), brg = map.getBearing();
    const ch = map.getContainer().clientHeight || 800;
    const mpp = 40075016.686 * Math.cos(c.lat * RAD) / (512 * Math.pow(2, map.getZoom()));
    const dist = focal * ch * mpp;                       // camera to the centre point, metres
    const sp = Math.sin(pitch * RAD), cp = Math.cos(pitch * RAD);
    const sb = Math.sin(brg * RAD), cb = Math.cos(brg * RAD);
    const [cx, cn] = toLocal(c.lat, c.lng);              // east, north
    return {
      x: cx - sb * dist * sp,
      y: dist * cp,
      z: -(cn - cb * dist * sp),
      dx: sb * sp, dy: -cp, dz: -cb * sp,
      vfov: 2 * Math.atan(innerHeight / (2 * focal * ch)) / RAD
    };
  }

  /** Screen y of the horizon, in map-container pixels. Points at infinity sit
   *  `focal / tan(pitch)` heights above the centre of the view. */
  function horizonY(pitch) {
    const h = map.getContainer().clientHeight || 800;
    return h * (0.5 - focal / Math.tan(pitch * RAD));
  }

  /** Screen pixels per world metre at a given place on the ground.
   *
   *  Measured rather than derived: project the point and a point 40 m to its
   *  side, and take the distance between them. That gets perspective, terrain
   *  and whatever else the transform is doing for free, and it is two matrix
   *  multiplies. The side-step is perpendicular to the heading so it is never
   *  foreshortened by the tilt. */
  function scaleAt(lngLat, screen) {
    const q = destination(lngLat[1], lngLat[0], bearing + 90, 40);
    const p2 = map.project([q.lng, q.lat]);
    return Math.hypot(p2.x - screen.x, p2.y - screen.y) / 40;
  }

  /** Nearest point of a polyline to (px, py), all in local metres. */
  function nearestOn(xy, px, py) {
    if (xy.length === 1) {
      return { d: Math.hypot(px - xy[0][0], py - xy[0][1]), x: xy[0][0], y: xy[0][1] };
    }
    let best = Infinity, bx = xy[0][0], by = xy[0][1];
    for (let i = 0; i < xy.length - 1; i++) {
      const ax = xy[i][0], ay = xy[i][1];
      const dx = xy[i + 1][0] - ax, dy = xy[i + 1][1] - ay;
      const len2 = dx * dx + dy * dy;
      let t = len2 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const qx = ax + t * dx, qy = ay + t * dy;
      const d2 = (px - qx) ** 2 + (py - qy) ** 2;
      if (d2 < best) { best = d2; bx = qx; by = qy; }
    }
    return { d: Math.sqrt(best), x: bx, y: by };
  }

  /* ---------- the frame ----------
   *
   * Rolling the picture is done in CSS, because MapLibre 4 has no roll axis,
   * and a rotated rectangle only keeps covering the screen if it is big
   * enough: for any angle at all, a square whose side is the screen's
   * diagonal. So on a desktop the map is grown to that square, hanging well
   * past every edge, and the window shows its middle.
   *
   * That would narrow the view - the window is now a small part of the
   * container, and MapLibre sets its camera distance from the container's
   * height - so the field of view is widened by exactly the amount that puts
   * the same picture back in the window. It is the same pinhole camera with a
   * larger sensor behind it; nothing in the visible frame changes, there is
   * just more of it painted off-screen for the roll to bring in. */

  function getFov() {
    if (typeof map.getVerticalFieldOfView === 'function') return map.getVerticalFieldOfView();
    return map.transform ? map.transform.fov : 36.87;
  }

  function setFov(deg) {
    if (typeof map.setVerticalFieldOfView === 'function') map.setVerticalFieldOfView(deg);
    else if (map.transform) map.transform.fov = deg;
  }

  function fitFrame() {
    const w = innerWidth, h = innerHeight;
    canRoll = matchMedia('(pointer: fine)').matches;
    if (craft === 'jet') {
      // The jet's picture is the map's own: it rolls and looks up by itself
      // (MapLibre 5), so nothing hangs past the screen and the field of
      // view is simply the window's.
      ox = 0; oy = 0;
      const rs0 = document.documentElement.style;
      rs0.setProperty('--fly-ox', '0px');
      rs0.setProperty('--fly-oy', '0px');
      if (map.setPixelRatio) map.setPixelRatio(Math.min(devicePixelRatio || 1, PIXEL_CAP));
      map.resize();
      setFov(jt.fov);
      focal = 0.5 / Math.tan((jt.fov / 2) * RAD);
      if (jt.pit) jt.pit.resize(w, h, Math.min(devicePixelRatio || 1, PIXEL_CAP));
      return;
    }
    if (craft === 'bike' && bk.cam === 0) {
      // The chase camera leans by ROLL_MAX at most, on any device: a corner
      // of the screen turned by that angle reaches half the other side times
      // its sine past the edge, and that is all the map needs to hang over.
      const s = Math.sin(BIKE.ROLL_MAX * RAD);
      ox = Math.ceil(h * 0.5 * s) + 2;
      oy = Math.ceil(w * 0.5 * s) + 2;
    } else if (canRoll || craft === 'hawk' || craft === 'falkor') {
      // The hawk banks on a phone too: a bird that turns flat is not a bird.
      const d = Math.ceil(Math.hypot(w, h));
      ox = Math.ceil((d - w) / 2);
      oy = Math.ceil((d - h) / 2);
    } else if (craft === 'balloon') {
      // No roll on touch, but the basket still sways, and a picture tilted
      // by a few degrees needs a little material past each edge: a corner
      // of the screen rotated by `a` reaches about half the other side
      // times sin(a) beyond it. Eight per cent covers nine degrees.
      ox = Math.ceil(h * 0.08);
      oy = Math.ceil(w * 0.08);
    } else {
      ox = 0;
      oy = 0;
    }
    const rs = document.documentElement.style;
    rs.setProperty('--fly-ox', `${ox}px`);
    rs.setProperty('--fly-oy', `${oy}px`);
    // A retina screen would have the map fill four device pixels for every
    // css pixel of a canvas that is already twice the screen. Satellite tiles
    // at flying speed do not repay that, and the frame time does.
    if (map.setPixelRatio) map.setPixelRatio(Math.min(devicePixelRatio || 1, PIXEL_CAP));
    map.resize();

    setLens(craft === 'bike' ? BIKE.VFOV : craft === 'hawk' && hk.fov ? hk.fov : VFOV);

    // The bike's canvas is the window, not the container: the lean is put
    // into its camera rather than into CSS, so it never needs material past
    // the edges, and it is a quarter the pixels of the map's square.
    if (bk.rig) bk.rig.resize(w, h, Math.min(devicePixelRatio || 1, PIXEL_CAP));
    if (br.rig) br.rig.resize(w, h, Math.min(devicePixelRatio || 1, PIXEL_CAP));
    if (hr.rig) hr.rig.resize(w, h, Math.min(devicePixelRatio || 1, PIXEL_CAP));
    if (fr.rig) fr.rig.resize(w, h, Math.min(devicePixelRatio || 1, PIXEL_CAP));
  }

  /** Give the window this vertical field of view. The map's container is
   *  larger than the window, so what the map is told is wider. */
  function setLens(vfov) {
    const h = innerHeight;
    const ch = map.getContainer().clientHeight || (h + 2 * oy);
    const dist = 0.5 * h / Math.tan((vfov / 2) * RAD);
    // MapLibre caps the field of view at 60 degrees. An ultrawide screen asks
    // for more and gets a slightly narrower view instead of a broken one;
    // `focal` is taken from what was actually set, so the geometry stays true.
    const fov = clamp((2 * Math.atan((0.5 * ch) / dist)) / RAD, 10, 60);
    setFov(fov);
    focal = 0.5 / Math.tan((fov / 2) * RAD);
  }

  /* ---------- the world, precomputed once per flight ----------
   *
   * Everything the reveal test needs, in a flat local metric frame so that a
   * frame costs arithmetic and no trigonometry. Rebuilt on entry rather than
   * kept live: layers can be switched while flying only by leaving first. */

  let refLat = 0, refLng = 0, mPerLng = 0;

  const toLocal = (lat, lng) => [(lng - refLng) * mPerLng, (lat - refLat) * M_PER_DEG_LAT];
  const toLngLat = (x, y) => [refLng + x / mPerLng, refLat + y / M_PER_DEG_LAT];

  /** A point a given fraction along a path, by arc length. Photos of one trail
   *  are spread along it instead of stacked on its first vertex - a trail with
   *  four pictures should read as four places, which is what it is. */
  function alongPath(path, frac) {
    if (path.length === 1) return path[0];
    const segs = [];
    let total = 0;
    for (let i = 0; i < path.length - 1; i++) {
      const d = Math.hypot(path[i + 1][1] - path[i][1], path[i + 1][0] - path[i][0]);
      segs.push(d);
      total += d;
    }
    let want = total * frac, acc = 0;
    for (let i = 0; i < segs.length; i++) {
      if (acc + segs[i] >= want) {
        const t = segs[i] ? (want - acc) / segs[i] : 0;
        return [path[i][0] + (path[i + 1][0] - path[i][0]) * t,
                path[i][1] + (path[i + 1][1] - path[i][1]) * t];
      }
      acc += segs[i];
    }
    return path[path.length - 1];
  }

  /** The pictures and videos of an item, in the order the app shows them. A
   *  video is a photo entry with `yt`; it floats as its thumbnail and plays
   *  when opened. */
  const mediaOf = (entry) =>
    (entry.item.photos || []).filter((p) => p && (p.yt || p.thumb || p.full));

  function buildWorld() {
    refLat = pos.lat;
    refLng = pos.lng;
    mPerLng = M_PER_DEG_LAT * Math.cos(refLat * RAD);

    world = [];
    shots = [];
    near = [];
    nearest = null;
    seen.clear();

    const items = [...Layers.visibleSegments(), ...Layers.visibleWaypoints()];
    const REACH = 30000;   // Houten and Curitiba are on the same map and are not here

    for (const it of items) {
      const path = it.path && it.path.length ? it.path
        : (it.lat != null && it.lng != null ? [[it.lat, it.lng]] : null);
      if (!path) continue;

      const xy = path.map(([lat, lng]) => toLocal(lat, lng));
      if (Math.hypot(xy[0][0], xy[0][1]) > REACH) continue;

      const entry = { id: it.id, name: it.name || '', item: it, xy, line: path.length > 1 };
      world.push(entry);

      const photos = mediaOf(entry).filter((p) => p.thumb || p.full);
      // A photo that knows where it was taken (`at`, read off the original's
      // EXIF) hangs there. The rest, which is every photo uploaded before
      // 24/10/2026, are spread evenly along the line among themselves.
      const loose = photos.filter((p) => !p.at);
      photos.forEach((p, i) => {
        // A waypoint has one coordinate and possibly several pictures, so they
        // are fanned onto a small ring rather than left in one pile.
        let at;
        if (p.at) {
          at = p.at;
        } else if (path.length > 1) {
          at = alongPath(path, (loose.indexOf(p) + 0.5) / loose.length);
        } else {
          const a = (i / Math.max(photos.length, 1)) * 360 + 40;
          const d = destination(path[0][0], path[0][1], a, photos.length > 1 ? 26 : 0);
          at = [d.lat, d.lng];
        }
        const [x, y] = toLocal(at[0], at[1]);
        shots.push({
          key: `${it.id}:${i}`,
          owner: entry,
          name: it.name || '',
          cap: p.cap || '',
          src: p.thumb || p.full,
          full: p.full || p.thumb,
          yt: p.yt || null,
          lngLat: [at[1], at[0]],
          x, y
        });
      });
    }
    hasTrails = world.some((e) => e.line);
  }

  /* ---------- reveal ----------
   *
   * Measured from a point ahead of the flyer rather than from underneath: at
   * this tilt, what is directly below is at the very bottom of the screen and
   * mostly out of it, and revealing things you cannot see is the same as not
   * revealing them. */

  function focusPoint(pitch) {
    if (craft === 'jet' && jt.ac) {
      // The jet's eye goes where the head does, up into the sky included,
      // so what is revealed is what is ahead on the ground along the track.
      return destination(pos.lat, pos.lng, jt.ac.track, clamp(alt * 2.2, 150, 2600) * 0.55);
    }
    const ahead = alt * Math.tan(pitch * RAD) * 0.55;
    return destination(pos.lat, pos.lng, bearing, ahead);
  }

  const EMPTY = { type: 'FeatureCollection', features: [] };

  function recompute(pitch, now) {
    const f = focusPoint(pitch);
    const [fx, fy] = toLocal(f.lat, f.lng);
    const reach = clamp(alt * REVEAL_K, REVEAL_MIN, REVEAL_MAX);

    near = [];
    for (const e of world) {
      const hit = nearestOn(e.xy, fx, fy);
      if (hit.d > reach) { seen.delete(e.id); continue; }
      if (!seen.has(e.id)) seen.set(e.id, now);
      // Eased so a trail arrives as a glow that swells rather than a line that
      // switches on, and a pulse for the first second it is in range: finding
      // something should be an event.
      const t = 1 - hit.d / reach;
      const pulse = Math.exp(-(now - seen.get(e.id)) / 0.85) * 0.75;
      let g = t * t * (3 - 2 * t);
      // The trails view lights a trail hard almost as soon as it is in range,
      // still from nothing at the edge so it swells rather than pops: a fifth
      // of the way in it is already half lit, halfway in it is nearly full.
      if (view === 'trails') g = 1 - Math.pow(1 - g, 3);
      e.g = clamp(g + pulse, 0, 1);
      e.d = hit.d;
      e.at = toLngLat(hit.x, hit.y);
      near.push(e);
    }
    near.sort((a, b) => a.d - b.d);
    nearest = near[0] || null;

    const src = map.getSource('fly-trails');
    if (src) {
      const halo = view === 'trails' ? 1 : 0.7;
      src.setData({
        type: 'FeatureCollection',
        features: near.filter((e) => e.line).slice(0, MAX_LINES).map((e) => ({
          type: 'Feature',
          properties: { g: e.g, h: e.g * halo },
          geometry: {
            type: 'LineString',
            coordinates: e.item.path.map(([lat, lng]) => [lng, lat])
          }
        }))
      });
    }

    paintChips();
    return { fx, fy };
  }

  /* ---------- floating photos ----------
   *
   * Sized in world metres and projected, so approaching one really does make
   * it bigger - the growth is perspective, not a distance curve. The card
   * hangs above its point on a tether, because a picture lying flat on a
   * trail at this tilt is a smear and a picture with nothing under it belongs
   * nowhere. */

  function cardFor(shot) {
    let node = cards.get(shot.key);
    if (node) return node;
    node = document.createElement('div');
    node.className = 'fly-card' + (shot.yt ? ' video' : '');
    // The halo is the click target, wider than the card by a finger's width:
    // the card is moving while you aim at it, and a target that has to be hit
    // exactly is not a target you can hit from a moving aircraft.
    node.innerHTML =
      `<i class="fly-card-hit"></i>` +
      `<div class="fly-card-img"><img alt="" decoding="async" referrerpolicy="no-referrer"></div>` +
      `<div class="fly-card-cap"></div>`;
    const img = node.querySelector('img');
    // A picture that will not load is a black rectangle hanging over a trail,
    // which reads as a fault in the trail rather than in the file. Mark it and
    // it stops being a place you can fly to.
    img.addEventListener('error', () => { shot.dead = true; node.hidden = true; });
    img.src = shot.src;
    node.querySelector('.fly-card-cap').textContent = shot.name;
    node.addEventListener('click', (e) => { e.stopPropagation(); openShot(shot); });
    worldEl.appendChild(node);
    cards.set(shot.key, node);
    return node;
  }

  function paintCards(pitch, fx, fy) {
    // Only the normal view hangs photos; applyView put the existing ones
    // away, and nothing here makes a new one until the view is back.
    if (view !== 'normal') return;
    const reach = clamp(alt * PHOTO_K, PHOTO_MIN, PHOTO_MAX);
    const vh = map.getContainer().clientHeight || 800;
    const sinP = Math.sin(pitch * RAD);

    // World size of a card, and how high above the ground it floats. Both
    // follow altitude so that a card is a similar size on screen whether you
    // are skimming or surveying - what changes with distance, and only that,
    // is how much bigger it gets as you approach it.
    // The bike flies at rooftop height, where a 22 m card a hundred metres
    // off would fill a third of the screen; its floors are lower.
    const isBike = craft === 'bike';
    const wMetres = clamp(alt * 0.20, isBike ? BIKE.CARD_W : 22, 90);
    const hMetres = clamp(alt * 0.18, isBike ? BIKE.CARD_H : 20, 90);

    // The window the viewer can actually see, in the map's own pixels. The map
    // hangs past the screen on every side, so its centre and the screen's
    // centre coincide but its edges are outside. Once the picture is rolled
    // the window is no longer axis-aligned in these pixels, and the whole
    // container is used instead: a few cards painted where nobody sees them
    // are cheaper than a card missing from a corner that has just rolled in.
    const cw = map.getContainer().clientWidth;
    const free = craft === 'jet';        // the map's own roll: the window is the container
    const rolled = !free && Math.abs(bank) > 6;
    const x0 = rolled ? -40 : ox - 40;
    const x1 = rolled ? cw + 40 : ox + innerWidth + 40;
    const y1 = rolled ? vh + 40 : oy + innerHeight + 40;

    const [mx, my] = toLocal(pos.lat, pos.lng);
    const live = [];
    for (const s of shots) {
      if (s.dead) continue;
      const d = Math.hypot(s.x - fx, s.y - fy);
      if (d > reach) continue;
      // Behind you is not a view. The projection folds points behind the
      // camera plane back onto the screen, so this cull is correctness and
      // not only economy.
      if (free) { if (!jetSees(s.x - mx, s.y - my)) continue; }
      else {
        const brgTo = Math.atan2(s.x - mx, s.y - my) / RAD;
        if (Math.abs(angleDiff(brgTo, bearing)) > 88) continue;
      }
      s.d = d;
      live.push(s);
    }
    live.sort((a, b) => a.d - b.d);

    const skyY = horizonY(pitch);
    const keep = new Set();
    const placed = [];

    for (const s of live) {
      if (placed.length >= MAX_CARDS) break;
      const p = free ? jetProject(s.x - mx, s.y - my) : map.project(s.lngLat);
      if (!p || !isFinite(p.x) || !isFinite(p.y)) continue;
      // Right on the horizon a card is a smudge at the very top of the screen,
      // and it is the tether reaching up out of the frame that you notice, not
      // the picture. Those distances are the reveal radius doing its job; they
      // do not also need a photograph.
      if (!free && p.y < skyY + 26) continue;

      const ppm = free ? p.ppm : scaleAt(s.lngLat, p);
      if (!isFinite(ppm) || ppm <= 0) continue;

      const w = clamp(wMetres * ppm, CARD_MIN_PX, innerHeight * CARD_MAX_VH);
      // From the jet the tilt is the angle to this card, not the camera's.
      const tilt = free ? Math.hypot(s.x - mx, s.y - my) / Math.hypot(s.x - mx, s.y - my, alt) : sinP;
      const tether = clamp(hMetres * ppm * tilt, 6, innerHeight * 0.22);
      const cardH = w * 0.75 + 26;

      // Off the screen is off the screen. The heading test above only rejects
      // what is behind the camera; a photo a little to the side and close by
      // passes it and still lands two thousand pixels below the bottom edge,
      // because at this tilt the ground under you is not in the picture. Those
      // were counting against the ten slots and showing nothing.
      if (p.x + w / 2 < x0 || p.x - w / 2 > x1) continue;
      if (p.y - tether - cardH > y1) continue;

      // Nearest wins the spot. Cards are placed closest-first, so a photo that
      // would land on top of one already placed is the further of the two and
      // is the one to drop - otherwise a trail with eight pictures becomes one
      // illegible pile and hides the trail beside it.
      let clash = false;
      for (const q of placed) {
        if (Math.abs(p.x - q.x) < (w + q.w) * 0.5 &&
            Math.abs(p.y - q.y) < (w + q.w) * 0.4) { clash = true; break; }
      }
      if (clash) continue;
      placed.push({ x: p.x, y: p.y, w });
      // Fades in over the outer fifth of the range, so cards arrive rather
      // than pop, and never fully vanishes while in range.
      const fade = clamp((1 - s.d / reach) * 5, 0, 1);

      const node = cardFor(s);
      if (free) {
        // Standing on the world and not on the screen: banked, the card
        // leans with the horizon, hung on its tether from the ground point.
        node.style.transformOrigin = '0 0';
        node.style.transform =
          `translate3d(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px, 0) rotate(${(-clamp(jt.cam.roll, -55, 55)).toFixed(1)}deg) translate(-50%, -100%) translateY(${(-tether).toFixed(1)}px)`;
      } else {
        node.style.transform =
          `translate3d(${p.x.toFixed(1)}px, ${(p.y - tether).toFixed(1)}px, 0) translate(-50%, -100%)`;
      }
      node.style.width = `${w}px`;
      node.style.setProperty('--tether', `${tether}px`);
      node.style.opacity = fade;
      node.style.zIndex = String(4000 - Math.round(s.d));
      node.classList.toggle('small', w < 88);
      node.hidden = false;
      keep.add(s.key);
    }

    for (const [key, node] of cards) {
      if (!keep.has(key)) node.hidden = true;
    }
  }

  function paintChips() {
    if (view === 'clean') return;   // applyView hid them; nothing to paint
    const keep = new Set();
    // Five names fit across a laptop and pile on top of each other across a
    // phone, where they are also the widest thing on the screen. In the
    // trails view the names are what is being looked at, so more of them.
    const phone = innerWidth < 560;
    const cap = view === 'trails' ? (phone ? 4 : MAX_CHIPS_TRAILS) : (phone ? 2 : MAX_CHIPS);
    const pick = near.filter((e) => e.g > 0.42 && e.name).slice(0, cap);
    const vh = map.getContainer().clientHeight || 800;
    // The bottom strip belongs to the instruments, and the nearest trail's name
    // is already printed there. A chip that lands under it prints the same
    // words twice, half of each behind the other.
    const floor = (vh - innerHeight) / 2 + innerHeight - 96;
    // And the map hangs past the sides of the screen: a chip centred out
    // there is a word cut in half at the edge. Once the picture is rolled
    // the window is not axis-aligned in these pixels, and the whole
    // container is allowed, as with the cards.
    const free = craft === 'jet';
    const rolled = !free && Math.abs(bank) > 6;
    const [jmx, jmy] = free ? toLocal(pos.lat, pos.lng) : [0, 0];
    const x0 = rolled ? -40 : ox + 16;
    const x1 = rolled ? (map.getContainer().clientWidth || innerWidth) + 40 : ox + innerWidth - 16;

    for (const e of pick) {
      const ex = free ? (e.at[0] - refLng) * mPerLng - jmx : 0, ey = free ? (e.at[1] - refLat) * M_PER_DEG_LAT - jmy : 0;
      const p = free ? jetProject(ex, ey) : map.project([e.at[0], e.at[1]]);
      if (!p || !isFinite(p.x) || !isFinite(p.y)) continue;
      let node = chips.get(e.id);
      if (!node) {
        node = document.createElement('div');
        node.className = 'fly-chip';
        worldEl.appendChild(node);
        chips.set(e.id, node);
      }
      node.textContent = e.name;
      if (free) {
        node.style.transformOrigin = '0 0';
        node.style.transform =
          `translate3d(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px, 0) translate(-50%, -175%)`;   // a name stays level with the screen: it is read, not looked at
      } else node.style.transform =
        `translate3d(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px, 0) translate(-50%, -175%)`;
      node.style.fontSize =
        `${clamp(CHIP_MIN_PX + (e.g - 0.42) * 34, CHIP_MIN_PX, CHIP_MAX_PX)}px`;
      node.style.opacity = clamp((e.g - 0.42) * 3.4, 0, 1);
      node.style.zIndex = String(3000 - Math.round(e.d));
      node.hidden = free
        ? !jetSees(ex, ey) || p.y < 0 || p.y > innerHeight || p.x < 16 || p.x > innerWidth - 16
        : p.y < -80 || p.y > floor || p.x < x0 || p.x > x1;
      keep.add(e.id);
    }
    for (const [id, node] of chips) if (!keep.has(id)) node.hidden = true;
  }

  /* ---------- the flight ---------- */

  /** The stick's response: nothing inside the dead zone, then a curve that is
   *  gentle near the middle and firm at the edge, so small corrections are
   *  possible and a hard turn is still there when it is wanted. */
  function stick(v) {
    const a = Math.abs(v);
    if (a <= DEAD) return 0;
    const s = (a - DEAD) / (1 - DEAD);
    return Math.sign(v) * Math.pow(s, 1.6);
  }

  const altMin = () => (craft === 'balloon' ? BAL.ALT_MIN : craft === 'hawk' ? HAWK.ALT_MIN : craft === 'falkor' ? FALKOR.ALT_MIN : ALT_MIN);

  /** The tilt the altitude asks for, before trim and sway. */
  function basePitch() {
    if (craft === 'hawk' || craft === 'falkor') {
      const K = craft === 'hawk' ? HAWK : FALKOR;
      const th = clamp((alt - K.ALT_MIN) / (K.PITCH_SURVEY - K.ALT_MIN), 0, 1);
      return lerp(K.PITCH_LOW, K.PITCH_HIGH, Math.sqrt(th));
    }
    const isBal = craft === 'balloon';
    const lo = isBal ? BAL.PITCH_LOW : PITCH_LOW;
    const hi = isBal ? BAL.PITCH_HIGH : PITCH_HIGH;
    const t = clamp((alt - altMin()) / ((isBal ? BAL.ALT_MAX : ALT_SURVEY) - altMin()), 0, 1);
    return lerp(lo, hi, Math.sqrt(t));
  }

  function viewPitch() {
    if (craft === 'hawk') return clamp(basePitch() + pitchTrim, HAWK.PITCH_MIN, HAWK.PITCH_MAX);
    if (craft === 'falkor') return clamp(basePitch() + pitchTrim, FALKOR.PITCH_MIN, FALKOR.PITCH_MAX);
    const isBal = craft === 'balloon';
    return clamp(basePitch() + pitchTrim - (isBal ? bal.pit - br.glance * BAL.GLANCE : 0),
                 isBal ? BAL.PITCH_MIN : PITCH_MIN, PITCH_MAX);
  }

  /** Where the stick is, or nothing if the mouse is busy being a mouse: on a
   *  photo, on a button, on the help card, outside the window. */
  function readStick(now) {
    // A card that slid out of range while the cursor rested on it would
    // otherwise hold the stick until the mouse next moved.
    if (hover.card && hover.card.hidden) hover.card = null;
    const held = !!hover.card && now - hover.since > HOVER_MS;   // the cursor is on a photo
    const steer = canRoll && mouse.in && armed && intro.hidden && !hover.hud && !held;
    const g = steer ? stickGain * stickGain : 0;
    const sx = stick(mouse.nx) * g;
    // The other axis, for the bike: the cursor below the middle is the
    // rider leaning back, nose up, the way a stick pulled back is; above it
    // is leaning forward and down. The jet and the balloon do not read it.
    const sy = stick(mouse.ny) * g;
    const keyTurn = (keys.has('ArrowRight') ? 1 : 0) - (keys.has('ArrowLeft') ? 1 : 0);
    const keyPitch = (keys.has('ArrowDown') ? 1 : 0) - (keys.has('ArrowUp') ? 1 : 0);
    return { held, turnIn: clamp(sx + keyTurn, -1, 1), pitchIn: clamp(sy + keyPitch, -1, 1), mx: sx, my: sy };
  }

  /** ISA speed of sound at a height: 340 m/s at sea level, falling 4 m/s per
   *  kilometre with the temperature until the tropopause, level above it. */
  const soundSpeed = (h) => (h < ALT_TROPO ? 340.3 - 0.00411 * h : 295.1);

  /** The F-16's limits at a height: the local speed of sound, the most the
   *  afterburner gives, and the most the dry engine gives. */
  function envelope(h) {
    const t = clamp(h / ALT_FAST, 0, 1);
    const a = soundSpeed(h);
    return { a, top: lerp(MACH_SL, MACH_HI, t) * a, mil: lerp(MACH_MIL_SL, MACH_MIL_HI, t) * a };
  }

  /* ---------- the jet's flight ----------
   *
   * The flight is f16_core.js; this is the pilot. The mouse is the stick in
   * both axes, as it is for the bike: to the side is a roll, and towards
   * you (down the screen) is a pull, in g. The arrows are the same stick
   * for a hand that prefers keys, eased so that a tap is a nudge and not
   * nine g. W and S, the wheel, and the mouse button move the throttle,
   * and it stays where it is put: this is an aeroplane, and an aeroplane
   * whose engine winds down when you let go is a glider. A and D are the
   * pedals. */

  const JET_SAY = {
    gear: 'התרסקות: נגעת בקרקע עם גלגלים למעלה',
    sink: 'התרסקות: קצב שקיעה גבוה מדי בנגיעה',
    roll: 'התרסקות: כנף נגעה בקרקע',
    pitch: 'התרסקות: זווית האף בנגיעה',
    drift: 'התרסקות: נגיעה בהחלקה הצדה'
  };

  /** Put the aircraft in the air over where it is, level, at a speed it can
   *  fly at. At take-off, after a crash, and on R. */
  function jetReset(keepPlace) {
    const a = jt.ac;
    const [x, y] = keepPlace ? [a.pos[0], -a.pos[2]] : toLocal(pos.lat, pos.lng);
    a.reset({ x, z: -y, alt: JET.ALT_START, bearing: keepPlace ? a.heading : bearing, speed: JET.V_START });
    a.lever = 0.52;
    jt.maxG = 1; jt.gInt = 0; jt.kx = jt.ky = jt.rud = 0; jt.crashAt = 0; jt.pull = false;
    sonic = false;
  }

  /** Whether a point on the ground, east and north of the aircraft in
   *  metres, is in front of the pilot's eye and below the horizon enough to
   *  be a place and not a smear. */
  function jetSees(dx, dy) {
    const f = jt.cam.f, d = Math.hypot(dx, dy, alt) || 1;
    if ((dx * f[0] - alt * f[1] - dy * f[2]) / d < 0.2) return false;
    return alt / d > 0.02;
  }

  /** The jet, one frame. Returns how much afterburner it wants heard. */
  function jetControls(dt, now) {
    const a = jt.ac;
    if (a.crashed) {
      if (now > jt.crashAt) { jetReset(true); say('חזרה לאוויר', 1600); }
      return 0;
    }

    // ---- hands ----
    const st = readStick(now);
    const kx = (keys.has('ArrowRight') ? 1 : 0) - (keys.has('ArrowLeft') ? 1 : 0);
    const ky = (keys.has('ArrowDown') ? 1 : 0) - (keys.has('ArrowUp') ? 1 : 0);
    jt.kx += clamp(kx * 0.8 - jt.kx, -dt * 3.5, dt * 3.5);
    jt.ky += clamp(ky * 0.7 - jt.ky, -dt * 2.6, dt * 2.6);
    const mx = jt.lookHold ? 0 : st.mx, my = jt.lookHold ? 0 : st.my;
    a.stickX = clamp(mx + jt.kx + tb.steer, -1, 1);
    a.stickY = clamp(my + jt.ky + tb.pitch, -1, 1);
    const rud = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
    jt.rud += clamp(rud - jt.rud, -dt * 4, dt * 4);
    a.rudder = jt.rud;
    const up = keys.has('KeyW') || hold || touchHold || tb.throttleUp;
    const down = keys.has('KeyS') || tb.throttleDown;
    if (up || down) a.lever = clamp(a.lever + ((up ? 1 : 0) - (down ? 1 : 0)) * dt / 2.2, 0, 1);
    // On the ground the speed-brake switch is the wheel brakes too: a phone
    // has no space bar.
    a.brake = keys.has('Space') || (a.grounded && a.boards);

    a.step(dt);

    for (const ev of a.events) {
      if (ev === 'crash') {
        jt.crashAt = now + 2800;
        Engine.crash();
        say(JET_SAY[a.crashWhy] || 'התרסקות', 2800, 'crash');
        bk.crashes++;
      } else if (ev === 'touchdown') {
        say(a.sinkAtTouch < 2 ? 'נחיתה חלקה' : a.sinkAtTouch < 4 ? 'נחיתה' : 'נחיתה קשה', 2200);
      } else if (ev === 'liftoff') say('באוויר', 1400);
      else if (ev === 'gear-down') say('גלגלים למטה ונעולים', 1600);
      else if (ev === 'gear-up') say('גלגלים למעלה', 1400);
      else if (ev === 'refuel') say('תדלוק אווירי: המכלים מלאים', 2600);
      else if (ev === 'ap-off') say('טייס אוטומטי מנותק', 1600);
    }

    // ---- what the rest of the mode reads ----
    const [lng, lat] = toLngLat(a.pos[0], -a.pos[2]);
    pos = { lat, lng };
    alt = a.pos[1] + JET.EYE;
    bearing = a.heading;
    speed = a.tas;
    throttle = a.lever;
    bank = a.roll;
    gee = a.nz;
    if (a.nz > jt.maxG) jt.maxG = a.nz;
    mach = a.mach;
    // The buffet: the shocks walking over the wing through Mach 1, and the
    // wing itself complaining at a high angle of attack.
    const aoa = a.alpha / RAD;
    buffet = a.grounded ? 0 : Math.max(clamp(1 - Math.abs(mach - 1) / TRANS_W, 0, 1),
      clamp((aoa - 15) / 9, 0, 1) * clamp(a.qbar / 6000, 0, 1) * 0.7);
    if (!sonic && mach >= 1) { sonic = true; booms++; Engine.boom(); shockCone(); }
    else if (sonic && mach < 0.985) { sonic = false; shockCone(); }

    // The ground, coming: the height a pull-out from this dive would use,
    // with a second to notice, against the height there is.
    jt.pull = false;
    if (!a.grounded && a.vs < -8 && a.gear < 0.5) {
      const nAv = Math.max(1.5, Math.min(8, a.qbar * 27.87 * 1.35 / (a.mass * 9.81)));
      const need = a.tas * a.tas * (1 - Math.cos(a.gamma * RAD)) / (9.81 * (nAv - 1)) - a.vs * 1.2;
      jt.pull = a.pos[1] < need;
    }
    // Low, slow and sinking with the wheels up, or fast with them down.
    jt.config = (!a.grounded && a.gear < 0.99 && a.pos[1] < 300 && a.cas < 100 && a.vs < -1.5) ||
                (a.gear > 0.5 && a.tas > 160);

    // What the body takes. Sustained g drains the eyes from the outside in;
    // it comes back in a couple of seconds once the stick is eased.
    const over = a.nz > 6.5 ? (a.nz - 6.5) * 0.11 : a.nz < -1.5 ? (-1.5 - a.nz) * 0.25 : -0.45;
    jt.gInt = clamp(jt.gInt + over * dt, 0, 1);
    jt.red = a.nz < -1.5;
    return a.abf;
  }

  /** The pilot's eye: the head's turn on top of the aircraft's attitude,
   *  as the compass bearing, the tilt from straight down and the roll that
   *  MapLibre's camera is given. */
  function jetView() {
    const m = Viper.mod, a = jt.ac;
    let q = m.qmul(a.q, m.qaxis([0, 1, 0], -jt.look.yaw));
    q = m.qmul(q, m.qaxis([1, 0, 0], jt.look.pitch));
    const f = m.qrot(q, [0, 0, -1]), u = m.qrot(q, [0, 1, 0]);
    const el = Math.asin(clamp(f[1], -1, 1));
    let brg, roll;
    if (Math.abs(f[1]) > 0.9998) {
      // Straight up or straight down there is no bearing to look along; the
      // top of the picture is the only direction there is.
      const sg = f[1] > 0 ? -1 : 1;
      brg = Math.atan2(sg * u[0], -sg * u[2]);
      roll = 0;
    } else {
      brg = Math.atan2(f[0], -f[2]);
      // Level 'up' for this line of sight, and 'right' beside it.
      const k = f[1];
      let u0 = [-k * f[0], 1 - k * f[1], -k * f[2]];
      const l = Math.hypot(u0[0], u0[1], u0[2]);
      u0 = [u0[0] / l, u0[1] / l, u0[2] / l];
      const r0 = [f[1] * u0[2] - f[2] * u0[1], f[2] * u0[0] - f[0] * u0[2], f[0] * u0[1] - f[1] * u0[0]];
      roll = Math.atan2(u[0] * r0[0] + u[1] * r0[1] + u[2] * r0[2], u[0] * u0[0] + u[1] * u0[1] + u[2] * u0[2]);
    }
    const r = [f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]];
    jt.cam = { bearing: (brg / RAD + 360) % 360, pitch: 90 + el / RAD, roll: roll / RAD, f, u, r };
    return jt.cam;
  }

  /** A point on the ground, east and north of the aircraft in metres, on
   *  the screen, with the pixels a metre spans there; null behind the eye.
   *  The eye's own pinhole and not map.project(): with the camera's centre
   *  lifted off the ground, as it is whenever the nose is above the
   *  horizon, MapLibre projects a place as if it were at the centre's
   *  height, and the trail's name is painted in the sky. */
  function jetProject(dx, dy) {
    const c = jt.cam;
    const z = dx * c.f[0] - alt * c.f[1] - dy * c.f[2];
    if (z < 1) return null;
    const F = innerHeight * focal;
    return {
      x: innerWidth / 2 + F * (dx * c.r[0] - alt * c.r[1] - dy * c.r[2]) / z,
      y: innerHeight / 2 - F * (dx * c.u[0] - alt * c.u[1] - dy * c.u[2]) / z,
      ppm: F / z
    };
  }

  /** The map's camera options for the pilot's eye where the aircraft is. */
  function jetPose() {
    const c = jetView();
    return map.calculateCameraOptionsFromCameraLngLatAltRotation(
      new maplibregl.LngLat(pos.lng, pos.lat), Math.max(alt, 1.2), c.bearing, c.pitch, c.roll);
  }

  /** The head: eased to where it was asked to look, and the lens with it. */
  function jetHead(dt) {
    const m = Viper.mod;
    const k = clamp(dt * (jt.lookHold ? 18 : 7), 0, 1);
    jt.look.yaw += (jt.lookWant.yaw - jt.look.yaw) * k;
    jt.look.pitch += (jt.lookWant.pitch - jt.look.pitch) * k;
    // Without the cockpit there is nothing near to keep in the frame, so the
    // lens is longer: the symbols and the town are half as big again.
    const want = jt.zoom ? JET.VFOV_ZOOM : jt.mode === 'hud' ? JET.VFOV_HUD : JET.VFOV;
    if (Math.abs(jt.fov - want) > 0.05) {
      jt.fov += (want - jt.fov) * clamp(dt * 8, 0, 1);
      setFov(jt.fov);
      focal = 0.5 / Math.tan((jt.fov / 2) * RAD);
    }
    if (!jt.lookHold) { jt.lookWant.yaw = 0; jt.lookWant.pitch = jt.mode === 'hud' ? -4 * RAD : m.LOOK_PITCH; }
  }

  /** Everything the cockpit draws from, and one frame of it. */
  function jetPaint() {
    if (!jt.pit || !jt.ac) return;
    const a = jt.ac;
    let stpt = null;
    if (nearest && nearest.at) {
      const [nx, ny] = toLocal(nearest.at[1], nearest.at[0]);
      const dx = nx - a.pos[0], dn = ny + a.pos[2];
      const d = Math.hypot(dx, dn, alt) || 1;
      stpt = {
        dir: [dx / d, -alt / d, -dn / d], nm: Math.hypot(dx, dn) / 1852, n: 1 + (near.indexOf(nearest) % 98),
        brg: (Math.atan2(dx, dn) / RAD + 360) % 360, name: nearest.name || '', at: [nx, ny]
      };
    }
    const s = {
      q: a.q, vel: a.vel, look: jt.look, vfov: jt.fov, sun: JET.SUN,
      shake: Math.max(buffet, a.grounded ? clamp(a.vg / 90, 0, 0.35) : 0) * (paused || jt.hold ? 0 : 1),
      nz: a.nz, maxG: jt.maxG, lever: a.lever, stickX: a.stickX, stickY: a.stickY,
      cas: a.cas * 1.943844, alt: a.pos[1] * 3.28084, ralt: a.pos[1] * 3.28084,
      hdg: a.heading, pitch: a.pitch, roll: a.roll, track: a.track, mach: a.mach,
      aoa: a.alpha / RAD, beta: a.beta / RAD, vs: a.vs * 196.85,
      gear: a.gear, gearDown: a.gearDown, sb: a.sb, ap: a.ap, limit: a.limit, over: a.over, pull: jt.pull,
      grounded: a.grounded, fuelLow: a.fuel < 450, config: jt.config, caution: jt.config || a.over || a.fuel < 450,
      t: performance.now() / 1000,
      rpm: a.rpm, noz: a.noz, ftit: a.ftit, oil: a.oil, ff: a.ff * 3600 * 2.204623, fuel: a.fuel * 2.204623,
      stpt, own: [a.pos[0], -a.pos[2]], world
    };
    jt.state = s;
    jt.pit.render(s);
    jt.drawn = true;
  }

  function jetGear() {
    const a = jt.ac;
    if (!a || a.crashed) return;
    if (a.grounded) { say('על הקרקע הגלגלים נשארים למטה', 1800); return; }
    a.gearDown = !a.gearDown;
    say(a.gearDown ? 'גלגלים יורדים' : 'גלגלים עולים', 1400);
  }
  function jetBoards() {
    const a = jt.ac;
    if (!a) return;
    a.boards = !a.boards;
    say(a.boards ? 'בלמי אוויר פתוחים' : 'בלמי אוויר סגורים', 1400);
  }
  function jetAuto() {
    const a = jt.ac;
    if (!a || a.grounded || a.crashed) return;
    a.ap = !a.ap;
    if (a.ap) {
      a.apAlt = a.pos[1];
      a.apRoll = Math.abs(a.roll) < 7 ? 0 : clamp(a.roll, -60, 60) * RAD;
      say(a.apRoll ? `טייס אוטומטי: שומר גובה והטיה, המטוס חג במעגל` : 'טייס אוטומטי: שומר גובה וכיוון', 2400);
    } else say('טייס אוטומטי מנותק', 1400);
  }
  function jetHold() {
    jt.hold = !jt.hold;
    say(jt.hold ? 'הטיסה מוקפאת. P להמשך' : 'ממשיכים', jt.hold ? 60000 : 1000);
  }
  function jetMode() {
    jt.mode = jt.mode === 'pit' ? 'hud' : 'pit';
    if (jt.pit) jt.pit.setMode(jt.mode);
    try { localStorage.setItem('dk.fly.pit', jt.mode); } catch (_) { /* fine */ }
    document.body.classList.toggle('fly-jet-hud', jt.mode === 'hud');
    say(jt.mode === 'hud' ? 'בלי תא הטייס: רק ה־HUD והנוף' : 'תא הטייס', 1600);
  }
  function jetRecover() {
    if (!jt.ac) return;
    jetReset(true);
    say('חזרה לטיסה ישרה ואופקית', 1600);
  }

  /* ---------- the balloon's flight ----------
   *
   * Same hands, different machine. The mouse still says where to face, the
   * button still says go, the arrows still say up and down; what changes is
   * what is on the other end of each. Up is the burner: it heats air, and
   * the air lifts you a few seconds later and goes on lifting after you let
   * go. Down is the parachute valve at the crown, and it lets that air out.
   * The button is the wind: hold it and the balloon is carried at the full
   * wind of its height, let go and it eases back to a drift, never to a
   * stop, because a balloon is never still. Facing somewhere is a request
   * the drift takes a couple of seconds to grant.
   *
   * The basket is a pendulum under the envelope, and everything the envelope
   * does reaches you through it. So every horizontal acceleration becomes a
   * lean the basket swings towards and past, and the picture rolls and tips
   * with the swing. That, and the silence, is what makes it a balloon. */

  /** Slow, smooth, never-repeating noise in about -1..1: three sines that
   *  share no period. `ch` picks a channel with phases of its own, `rate`
   *  sets its tempo. */
  function turb(ch, rate) {
    const s = bal.seed[ch];
    const t = bal.t * rate;
    return 0.5 * Math.sin(t * 0.31 + s[0]) + 0.3 * Math.sin(t * 0.83 + s[1])
         + 0.2 * Math.sin(t * 1.93 + s[2]);
  }

  /** The balloon, one frame. Returns whether the burner is lit. */
  function balloonControls(dt, now) {
    bal.t += dt;

    // The launch burn holds the burner for you for the first seconds, so the
    // roar and the lift arrive together and say what the key does.
    if (bal.launch > 0) bal.launch -= dt;
    const burnerOn = (keys.has('ArrowUp') || touchBurn || bal.launch > 0) && bal.dT < BAL.DT_MAX;
    const ventOpen = keys.has('ArrowDown') || touchVent;
    bal.venting = ventOpen;

    // Heat. The burner feeds a plume, the plume becomes envelope heat over
    // MIX_T, the envelope loses heat to the air outside in proportion to
    // what it holds, and the valve dumps it. Lift is heat above what level
    // flight needs, so the envelope that lifted you sinks you once it has
    // cooled past that mark: the rhythm of short burns is not optional.
    bal.plume += ((burnerOn ? BAL.BURN_K : 0) - bal.plume) * clamp(dt / BAL.MIX_T, 0, 1);
    bal.dT += (bal.plume - bal.dT / BAL.COOL_T - (ventOpen ? BAL.VENT_K : 0)) * dt;
    if (alt <= BAL.ALT_MIN + 1) bal.dT = Math.max(bal.dT, BAL.DT_FLOOR);
    bal.dT = clamp(bal.dT, 0, BAL.DT_MAX + 8);

    // Lift against weight, drag against motion, a slow breath of thermal
    // luck on top, and a ceiling where the air is too thin to hold more.
    let lift = BAL.LIFT_K * (bal.dT - BAL.DT_EQ) + 220 * turb(3, 0.25);
    if (lift > 0) lift *= clamp((BAL.ALT_MAX - alt) / BAL.CEIL_FADE, 0, 1);
    const drag = (bal.vz > 0 ? BAL.DRAG_UP : BAL.DRAG_DOWN) * bal.vz * Math.abs(bal.vz);
    bal.vz += (lift - drag) / BAL.MASS * dt;
    alt += bal.vz * dt;
    if (alt <= BAL.ALT_MIN) {
      alt = BAL.ALT_MIN;
      // The basket touches down: a bump through the pendulum, harder the
      // faster you came.
      if (bal.vz < -0.4) {
        bal.pitV += bal.vz * 1.5;
        bal.rollV += bal.vz * (Math.random() - 0.5) * 2;
      }
      bal.vz = 0;
    }
    if (alt >= BAL.ALT_MAX) { alt = BAL.ALT_MAX; bal.vz = Math.min(bal.vz, 0); }

    // Facing. The stick turns the basket, slowly and with weight - these are
    // the rotation vents, not a rudder - and A and D do the same. The basket
    // also wanders a little on its own, the way one does.
    const { held, turnIn } = readStick(now);
    const rollIn = canRoll ? (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0) : 0;
    const want = clamp(turnIn + rollIn, -1, 1) * BAL.YAW_RATE;
    yaw += (want - yaw) * clamp(dt / (held ? 0.15 : BAL.YAW_T), 0, 1);
    bearing = (bearing + (yaw + 0.7 * turb(2, 1)) * dt + 360) % 360;

    // The wind. Its strength is the altitude's, its share is the button's,
    // and the basket follows both with a lag, so a press is felt as a pull
    // that builds and a release as a long glide.
    const open = hold || touchHold;
    bal.ride += ((open ? 1 : BAL.RIDE_IDLE) - bal.ride)
              * clamp(dt / (open ? BAL.RIDE_UP : BAL.RIDE_DOWN), 0, 1);
    const wind = clamp(BAL.WIND_BASE + alt * BAL.WIND_K, BAL.WIND_MIN, BAL.WIND_MAX) * bal.ride;
    speed += (wind - speed) * clamp(dt / BAL.SPEED_T, 0, 1);
    bal.drift = (bal.drift + angleDiff(bearing, bal.drift) * clamp(dt / BAL.DRIFT_T, 0, 1) + 360) % 360;
    if (speed) pos = destination(pos.lat, pos.lng, bal.drift, speed * dt);

    // The pendulum. Whatever accelerates the envelope reaches the basket as
    // a lean it swings towards and past: the wind taking hold tips you, a
    // turn leans you outward. Lightly damped, so it takes a few swings to
    // settle, and the turbulence channels see that it never quite does.
    const sb = Math.sin(bearing * RAD), cb = Math.cos(bearing * RAD);
    const vx = speed * Math.sin(bal.drift * RAD), vy = speed * Math.cos(bal.drift * RAD);
    let fwd = 0, lat = 0;
    if (dt > 0) {
      const ax = (vx - bal.pvx) / dt, ay = (vy - bal.pvy) / dt;
      fwd = ax * sb + ay * cb;
      lat = ax * cb - ay * sb;
    }
    bal.pvx = vx;
    bal.pvy = vy;
    const rollEq = clamp(lat * BAL.SWAY_GAIN, -BAL.SWAY_MAX, BAL.SWAY_MAX)
                 + 0.9 * turb(0, 1) + (burnerOn ? 0.5 * turb(4, 4) : 0);
    const pitEq = clamp(fwd * BAL.SWAY_GAIN, -BAL.SWAY_MAX, BAL.SWAY_MAX) + 0.6 * turb(1, 1);
    const w = BAL.SWAY_W, z = BAL.SWAY_Z;
    bal.rollV += (w * w * (rollEq - bal.roll) - 2 * z * w * bal.rollV) * dt;
    bal.roll += bal.rollV * dt;
    bal.pitV += (w * w * (pitEq - bal.pit) - 2 * z * w * bal.pitV) * dt;
    bal.pit += bal.pitV * dt;
    // The burner lighting is a small shove: the flame is never quite centred
    // and the envelope answers before the basket does.
    if (burnerOn && !bal.burning) {
      bal.pitV -= 1.4;
      bal.rollV += (Math.random() - 0.5) * 2;
      Engine.ignite();
    }
    bal.burning = burnerOn;
    bank = bal.roll;

    // Looking over the edge. W leans out and down, S back and up, and the
    // view follows slowly, as a body does.
    const elev = (keys.has('KeyS') ? 1 : 0) - (keys.has('KeyW') ? 1 : 0);
    const trimWant = elev > 0 ? BAL.TRIM_UP : elev < 0 ? -BAL.TRIM_DOWN : 0;
    pitchTrim += (trimWant - pitchTrim) * clamp(dt / 0.7, 0, 1);

    // The bar under the gauges shows heat here, not throttle; see paintHud.
    throttle = bal.dT / BAL.DT_MAX;
    return burnerOn ? 1 : 0;
  }

  /** The basket, the burner and the envelope, made on the first balloon
   *  flight and shown from then on. If three.js cannot be had the flight is
   *  the same flight with the flat rim along the bottom. The promise is for
   *  the take-off to wait on, and never fails: making the rig is a third of
   *  a second of drawing textures on a desktop and more on a phone, and it
   *  is better spent before the rise begins than as a stutter in the middle
   *  of it. One frame is drawn here too, so the shaders are compiled by the
   *  time the first real one is wanted. */
  function useBalloonRig() {
    if (typeof Balloon === 'undefined' || bare) return Promise.resolve();
    return Balloon.load().then(() => {
      if (!on || craft !== 'balloon' || bare) return;
      // Shadows are the dear part, and a phone can fly without them.
      if (!br.rig) br.rig = Balloon.makeRig(br.canvas, { shadows: matchMedia('(pointer: fine)').matches });
      br.canvas.hidden = false;
      br.rig.resize(innerWidth, innerHeight, Math.min(devicePixelRatio || 1, PIXEL_CAP));
      document.body.classList.add('fly-rig3d');
      paintRig(0);
    }).catch((err) => console.error('balloon: the basket did not load, flying with the flat rim', err));
  }

  /** Put the clear view, or the basket, on the screen: the body's class,
   *  the button's face, and the rig itself, which is made here if this is
   *  the first time in the flight that it has been wanted. */
  function applyBare(make = true) {
    const isHawk = on && craft === 'hawk';
    const isBal = on && craft === 'balloon';
    const isFalkor = on && craft === 'falkor';
    document.body.classList.toggle('fly-bare', (isBal || isHawk || isFalkor) && bare);
    if (elCab) {
      elCab.classList.toggle('off', bare);
      elCab.classList.toggle('hawk', craft === 'hawk');
      elCab.setAttribute('aria-pressed', bare ? 'true' : 'false');
      // The hawk has the same button for the same reason: its own head and
      // wings are in the picture, and sometimes only the ground is wanted.
      elCab.querySelector('b').textContent = craft === 'hawk' ? (bare ? 'בלי נץ' : 'נץ')
        : craft === 'falkor' ? (bare ? 'בלי דרקון' : 'דרקון') : (bare ? 'בלי סל' : 'סל');
      const what = craft === 'hawk' ? 'מבט נקי: בלי הנץ עצמו' : craft === 'falkor' ? 'מבט נקי: בלי פאלקור עצמו' : 'מבט נקי: בלי הסל והמבער';
      elCab.setAttribute('aria-label', what);
      elCab.title = `${what} (B)`;
    }
    if (isHawk) {
      if (bare) { if (hr.canvas) hr.canvas.hidden = true; } else if (make) useHawkRig();
      return;
    }
    if (isFalkor) {
      if (bare) { if (fr.canvas) fr.canvas.hidden = true; } else if (make) useFalkorRig();
      return;
    }
    if (!isBal) return;
    if (bare) {
      if (br.canvas) br.canvas.hidden = true;
      document.body.classList.remove('fly-rig3d');
      br.glance = 0;
    } else if (make) {
      useBalloonRig();
    }
  }

  /** B, or the basket button: the clear view on and off. */
  function toggleBare() {
    if (!on || (craft !== 'balloon' && craft !== 'hawk' && craft !== 'falkor')) return;
    bare = !bare;
    try { localStorage.setItem(KEY_BARE, bare ? '1' : '0'); } catch (_) { /* fine */ }
    applyBare();
  }

  /** One frame of the rig: what the flight is doing, for it to show. The
   *  look is the trim over its range, down to -1 leaning out over the rim
   *  and up to +1 with the head tipped back. */
  function paintRig(dt) {
    if (!br.rig || br.canvas.hidden) return;
    br.rig.update({
      burn, burning: !flying || bal.burning, vent: flying && bal.venting,
      roll: bal.roll, pit: bal.pit, rollV: bal.rollV, pitV: bal.pitV, bearing,
      look: pitchTrim >= 0 ? pitchTrim / BAL.TRIM_UP : pitchTrim / BAL.TRIM_DOWN,
      birds
    }, dt);
    br.glance = br.rig.state.glance || 0;
    // The birds are heard: a buzzard's mew from across the air, the chatter
    // of a hawk, nearer and louder from the one on the rim.
    for (const ev of br.rig.state.events || []) {
      if (ev.what === 'cry') Engine.cry(ev.b.key === 'buzzard' || ev.b.key === 'kite' ? 'mew' : 'kek', 0.35);
      else if (ev.what === 'land') Engine.cry(ev.b.key === 'buzzard' || ev.b.key === 'kite' ? 'mew' : 'kek', 0.6);
    }
    br.rig.render();
  }

  /* ---------- the birds, and the model: two buttons ---------- */

  const canModel = () => craft === 'balloon' || craft === 'hawk' || craft === 'falkor';
  /** The base map a flight of this aircraft is over. */
  function wantBase() {
    if (!m3d || !canModel() || typeof Model3D === 'undefined' || typeof BASEMAPS === 'undefined') return 1;
    const i = BASEMAPS.findIndex((b) => b.id === '3d');
    return i < 0 ? 1 : i;
  }

  function paintOptions() {
    if (elBirds) {
      elBirds.hidden = !on || craft !== 'balloon';
      elBirds.classList.toggle('off', !birds);
      elBirds.setAttribute('aria-pressed', birds ? 'true' : 'false');
      elBirds.querySelector('b').textContent = birds ? 'עופות' : 'בלי עופות';
    }
    if (el3d) {
      el3d.hidden = !on || !canModel() || typeof Model3D === 'undefined';
      el3d.classList.toggle('off', !m3d);
      el3d.setAttribute('aria-pressed', m3d ? 'true' : 'false');
      el3d.querySelector('b').textContent = m3d ? 'תלת־ממד' : 'צילום';
    }
  }

  /** R, or the bird button: the balloon's company, on and off. */
  function toggleBirds() {
    if (!on || craft !== 'balloon') return;
    birds = !birds;
    try { localStorage.setItem(KEY_BIRDS, birds ? '1' : '0'); } catch (_) { /* fine */ }
    paintOptions();
    say(birds ? 'העופות הדורסים חזרו' : 'בלי עופות דורסים', 1600);
  }

  /** 3, or the model button: the moshava as a model under you, or as the
   *  photograph. A change of base map is a change of style, which throws
   *  away every layer on the map; the flight goes on over it and puts its
   *  own back when the new style has loaded. */
  function toggle3d() {
    if (!on || !canModel() || swapping || typeof Model3D === 'undefined') return;
    m3d = !m3d;
    try { localStorage.setItem(KEY_M3D, m3d ? '1' : '0'); } catch (_) { /* fine */ }
    paintOptions();
    const next = wantBase();
    if (next === flyBase) return;
    swapping = true;
    flyBase = next;
    say(m3d ? 'המושבה כמודל תלת־ממדי' : 'חזרה לצילום הלוויין', 2200);
    map.once('style.load', () => setTimeout(() => {
      swapping = false;
      if (!on) return;
      restore.hidden = hideOverlays();
      map.setTerrain(null);
      addLayers();
      applyView();
      tick = 0;
    }, 60));
    setBasemap(next);
  }

  /* ---------- the hawk's flight ---------- */

  /** A number in 0..1 from two integers, the same every time. */
  function cellRand(i, j, k) {
    let h = (i * 374761393 + j * 668265263 + k * 2147483647) | 0;
    h = (h ^ (h >>> 13)) * 1274126177 | 0;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  /** The column of rising air that stands in one cell of the grid, in local
   *  metres, or null: a little over half the cells have one, somewhere in
   *  the cell, 70 to 130 metres across. */
  function thermalCell(i, j) {
    if (cellRand(i, j, 1) > 0.58) return null;
    const S = HAWK.CELL;
    return {
      x: (i + (cellRand(i, j, 2) - 0.5) * 0.7) * S,
      y: (j + (cellRand(i, j, 3) - 0.5) * 0.7) * S,
      r: 70 + 60 * cellRand(i, j, 4),
      k: 0.55 + 0.45 * cellRand(i, j, 5)
    };
  }

  /** The rising air at a place and a height, m/s: strongest in the middle
   *  of a column, beginning above the roofs and thinning out towards the
   *  top of what an eagle uses. */
  function thermal(lat, lng, h) {
    const [x, y] = toLocal(lat, lng);
    const ci = Math.round(x / HAWK.CELL), cj = Math.round(y / HAWK.CELL);
    let best = 0;
    for (let i = ci - 1; i <= ci + 1; i++) {
      for (let j = cj - 1; j <= cj + 1; j++) {
        const c = thermalCell(i, j);
        if (!c) continue;
        const d2 = ((x - c.x) * (x - c.x) + (y - c.y) * (y - c.y)) / (c.r * c.r);
        if (d2 < 1) best = Math.max(best, c.k * (1 - d2));
      }
    }
    return HAWK.THERMAL * best * clamp((h - 14) / 40, 0, 1) * clamp((HAWK.ALT_MAX - h) / 200, 0, 1);
  }

  /** What is under the hawk: the ground, or with the model showing, a roof. */
  function groundAt(lat, lng) {
    if (flyBase === 1 || typeof Model3D === 'undefined' || !Model3D.heightAt) return 0;
    return Model3D.heightAt(lng, lat);
  }

  /* A radius in metres, for a circle the map lays on the ground: a pixel at
   * this latitude is 132,071 m at zoom 0, halving with each zoom. */
  const groundR = (m) => ['interpolate', ['exponential', 2], ['zoom'],
    10, ['*', m, 2 ** 10 / 132071], 24, ['*', m, 2 ** 24 / 132071]];

  /** The hawk's own layers: the shimmer under each column of rising air,
   *  and the prey. Added with the trails' and removed with them. */
  function addHawkLayers() {
    if (craft !== 'hawk') return;
    if (!map.getSource('fly-thermals')) map.addSource('fly-thermals', { type: 'geojson', data: EMPTY });
    if (!map.getSource('fly-prey')) map.addSource('fly-prey', { type: 'geojson', data: EMPTY });
    const lay = (spec) => { if (!map.getLayer(spec.id)) map.addLayer(spec); };
    // Warm ground gives itself away: a pale disc, soft at the edge, barely
    // there. It is meant to be noticed by somebody looking for it.
    lay({ id: 'fly-thermal', type: 'circle', source: 'fly-thermals',
      paint: { 'circle-radius': groundR(['get', 'r']), 'circle-pitch-alignment': 'map', 'circle-pitch-scale': 'map',
        'circle-color': '#fff3cf', 'circle-opacity': ['*', 0.2, ['get', 'k']], 'circle-blur': 0.85 } });
    // The glint: what the fovea shows of something moving. A ring on the
    // ground around it, there only while it is being looked at closely or
    // is near.
    lay({ id: 'fly-prey-glint', type: 'circle', source: 'fly-prey',
      paint: { 'circle-radius': groundR(9), 'circle-pitch-alignment': 'map', 'circle-pitch-scale': 'map',
        'circle-color': 'rgba(255,255,255,0.1)', 'circle-stroke-color': '#fff7d6', 'circle-stroke-width': 2.5,
        'circle-stroke-opacity': ['get', 'g'], 'circle-opacity': ['get', 'g'] } });
    lay({ id: 'fly-prey-dot', type: 'circle', source: 'fly-prey',
      paint: { 'circle-radius': ['interpolate', ['linear'], ['zoom'], 14, 1.6, 18, 3.2, 22, 9],
        'circle-color': ['case', ['get', 'run'], '#b98a55', '#6a4d32'], 'circle-stroke-color': '#f4e7c8',
        'circle-stroke-width': 1, 'circle-opacity': ['get', 'o'], 'circle-stroke-opacity': ['get', 'o'] } });
  }

  /** The shimmer under the columns near enough to matter, redone when the
   *  hawk crosses into another cell. */
  function paintThermals() {
    const [x, y] = toLocal(pos.lat, pos.lng);
    const ci = Math.round(x / HAWK.CELL), cj = Math.round(y / HAWK.CELL);
    const key = `${ci},${cj}`;
    const src = map.getSource('fly-thermals');
    if (!src || prey.cell === key) return;
    prey.cell = key;
    const features = [];
    for (let i = ci - 5; i <= ci + 5; i++) {
      for (let j = cj - 5; j <= cj + 5; j++) {
        const c = thermalCell(i, j);
        if (!c) continue;
        features.push({ type: 'Feature', properties: { r: c.r * 0.8, k: c.k },
          geometry: { type: 'Point', coordinates: toLngLat(c.x, c.y) } });
      }
    }
    src.setData({ type: 'FeatureCollection', features });
  }

  /** Put one animal out on the ground: ahead of the hawk more often than
   *  behind, in the open, and never on a roof. */
  function preySpawn() {
    for (let tries = 0; tries < 12; tries++) {
      const d = HAWK.PREY_NEAR + Math.random() * (HAWK.PREY_FAR - HAWK.PREY_NEAR);
      const b = bearing + (Math.random() - 0.5) * (Math.random() < 0.7 ? 150 : 360);
      const at = destination(pos.lat, pos.lng, b, d);
      if (groundAt(at.lat, at.lng) > 0) continue;
      const kind = PREY_KINDS[Math.floor(Math.random() * PREY_KINDS.length)];
      prey.list.push({ id: ++prey.seq, kind, lat: at.lat, lng: at.lng, hdg: Math.random() * 360,
        t: Math.random() * 9, run: 0, gone: false });
      return;
    }
  }

  /** The prey, one frame: each wanders a little as a feeding animal does;
   *  one that sees the hawk low and slow overhead runs, and then is gone. */
  function preyStep(dt) {
    while (prey.list.length < HAWK.PREY) preySpawn();
    const low = !hk.perched && alt < HAWK.ALARM_H && hk.v < HAWK.ALARM_V;
    const [hx, hy] = toLocal(pos.lat, pos.lng);
    for (const q of prey.list) {
      const [x, y] = toLocal(q.lat, q.lng);
      const d = Math.hypot(x - hx, y - hy);
      q.d = d;
      if (d > HAWK.PREY_GONE) { q.gone = true; continue; }
      q.t += dt;
      if (q.run > 0) {
        q.run -= dt;
        const away = Math.atan2(x - hx, y - hy) / RAD;
        q.hdg += angleDiff(away, q.hdg) * clamp(dt * 3, 0, 1);
        const to = destination(q.lat, q.lng, q.hdg, q.kind.v * dt);
        q.lat = to.lat; q.lng = to.lng;
        if (q.run <= 0) q.gone = true;
      } else if (low && d < HAWK.ALARM_R) {
        q.run = 3.5;
        if (!hk.told.alarm) { hk.told.alarm = true; say(`ה${q.kind.name} ראתה אותך וברחה. צוללים מגבוה, לא חגים נמוך`, 3800); }
      } else if (Math.sin(q.t * 0.7 + q.id) > 0.55) {
        // a few steps, a stop, a few steps
        q.hdg += Math.sin(q.t * 1.9 + q.id * 3) * 60 * dt;
        const to = destination(q.lat, q.lng, q.hdg, 0.9 * dt);
        q.lat = to.lat; q.lng = to.lng;
      }
    }
    prey.list = prey.list.filter((q) => !q.gone);
    prey.tick -= dt;
    const src = map.getSource('fly-prey');
    if (src && prey.tick <= 0) {
      prey.tick = 0.12;
      const reach = 140 + alt * 1.2;                // the whole eye makes out what moves this near
      src.setData({ type: 'FeatureCollection', features: prey.list.map((q) => {
        // Seen through the fovea, or near: it glints, in a slow pulse.
        const seen = Math.max(hk.zoomK, clamp(1.4 - q.d / reach, 0, 1));
        const g = seen * (0.55 + 0.45 * Math.sin(q.t * 5));
        return { type: 'Feature', properties: { g: +g.toFixed(2), o: +clamp(0.35 + seen, 0, 1).toFixed(2), run: q.run > 0 },
          geometry: { type: 'Point', coordinates: [q.lng, q.lat] } };
      }) });
    }
  }

  /** The nearest prey to a point, and how far, in metres. */
  function preyNear(lat, lng) {
    const [x, y] = toLocal(lat, lng);
    let best = null, bd = Infinity;
    for (const q of prey.list) {
      const [qx, qy] = toLocal(q.lat, q.lng);
      const d = Math.hypot(qx - x, qy - y);
      if (d < bd) { bd = d; best = q; }
    }
    return { q: best, d: bd };
  }

  /** The hawk, one frame. */
  function hawkControls(dt, now) {
    hk.t += dt;
    const { turnIn, my } = readStick(now);
    const keyTurn = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
    const turn = clamp(turnIn + keyTurn, -1, 1);
    hk.turn = turn;
    if (hk.launch > 0) hk.launch -= dt;
    if (hk.strike > 0) hk.strike -= dt;
    if (hk.carry > 0) {
      hk.carry -= dt;
      if (hk.carry <= 0) say('ארוחה. הכוח חזר לכנפיים', 2200);
    }
    const stoopHeld = keys.has('ArrowDown') || keys.has('KeyS') || touchBurn;
    if (!stoopHeld) hk.stoopLock = false;
    const stoopKey = stoopHeld && !hk.stoopLock;
    const beatKey = !stoopKey && (hold || touchHold || keys.has('Space') || keys.has('ArrowUp') || keys.has('KeyW') || hk.launch > 0);

    // The eyes. The cursor under the middle of the screen looks down at the
    // ground, above it lifts them to the horizon; in a stoop they go where
    // the bird is going, and the cursor aims it.
    const lookIn = canRoll ? my : 0;
    const trimWant = (lookIn > 0 ? -HAWK.LOOK_DOWN : -HAWK.LOOK_UP) * lookIn - hk.stoop * HAWK.STOOP_LOOK;
    pitchTrim += (trimWant - pitchTrim) * clamp(dt / 0.35, 0, 1);

    // The fovea.
    hk.zoomK += ((hk.zoom ? 1 : 0) - hk.zoomK) * clamp(dt / HAWK.ZOOM_T, 0, 1);
    const fov = lerp(VFOV, HAWK.ZOOM_FOV, hk.zoomK * hk.zoomK * (3 - 2 * hk.zoomK));
    if (Math.abs(fov - hk.fov) > 0.04) { hk.fov = fov; setLens(fov); }

    paintThermals();
    preyStep(dt);

    if (hk.perched) {
      // Standing. It looks about, it rests, and a beat of the wings is the
      // jump into the air.
      bearing = (bearing + turn * 80 * dt + 360) % 360;
      bank += (0 - bank) * clamp(dt * 6, 0, 1);
      hk.camBank = bank * HAWK.CAM_BANK;
      hk.bankRate = 0;
      hk.flap = 0; hk.stoop = 0; hk.vz = 0; hk.v = 0; hk.lift = 0; hk.load = 1;
      speed = 0;
      hk.stamina = Math.min(1, hk.stamina + dt / (HAWK.REST * 0.5));
      throttle = hk.stamina;
      alt = groundAt(pos.lat, pos.lng) + HAWK.PERCH;
      if (beatKey && !hk.beatWas) {
        hk.perched = false;
        hk.v = 7; hk.vz = 3.2; hk.flap = 1;
        alt += 0.5;
        hk.launch = 1.2;
      }
      hk.beatWas = beatKey;
      return 0;
    }
    hk.beatWas = beatKey;

    // The wings: folded for a stoop, beating, or simply held out.
    hk.stoop += ((stoopKey ? 1 : 0) - hk.stoop) * clamp(dt / (stoopKey ? 0.4 : 0.5), 0, 1);
    const beating = beatKey && hk.stoop < 0.3;
    const power = beating ? (hk.stamina > 0.02 ? 1 : 0.3) : 0;
    hk.flap += (power - hk.flap) * clamp(dt * 4, 0, 1);
    hk.stamina = clamp(hk.stamina + (beating ? -dt / HAWK.TIRE : dt / HAWK.REST), 0, 1);
    if (beating && hk.stamina <= 0.02 && !hk.told.tired) {
      hk.told.tired = true;
      say('הכנפיים התעייפו. דואים, מחפשים אוויר חם, והכוח חוזר', 3800);
    }

    // The turn is the bank's, and the picture takes its share of the bank.
    const was = bank;
    bank += (turn * HAWK.BANK_MAX * (1 - 0.5 * hk.stoop) - bank) * clamp(dt / HAWK.BANK_T, 0, 1);
    hk.bankRate = dt > 0 ? (bank - was) / dt : 0;
    hk.camBank = bank * HAWK.CAM_BANK;
    bearing = (bearing + 9.81 * Math.tan(bank * RAD) / Math.max(hk.v, 7) / RAD * dt + 360) % 360;

    // Up and down, and how fast along.
    const lift = thermal(pos.lat, pos.lng, alt);
    hk.lift = lift;
    if (lift > 1.2 && !hk.told.thermal && hk.launch <= 0) {
      hk.told.thermal = true;
      say('אוויר חם עולה מתחתיך. חוגים בתוכו ועולים בלי לנפנף', 4200);
    }
    const vzWas = hk.vz;
    const bankLoad = 1 / Math.max(Math.cos(bank * RAD), 0.5);
    if (hk.stoop > 0.05) {
      // Wings shut: it falls along its own line of sight, so the middle of
      // the screen is where it is going to be.
      const vWant = lerp(HAWK.V_GLIDE, HAWK.V_STOOP, hk.stoop);
      hk.v += clamp(vWant - hk.v, -6 * dt, 10 * dt);
      const down = (90 - viewPitch()) * RAD;
      const vzWant = lerp(-HAWK.SINK, -hk.v * Math.sin(down), hk.stoop);
      hk.vz += (vzWant - hk.vz) * clamp(dt / 0.35, 0, 1);
    } else {
      // A glide sinks, more in a turn; a beat climbs; warm air lifts; and
      // speed over what the wings are asking for is height not yet taken.
      const vWant = lerp(HAWK.V_GLIDE, HAWK.V_FLAP, hk.flap);
      const vzWant = -HAWK.SINK * Math.pow(bankLoad, 1.5) + HAWK.CLIMB * hk.flap
                   + Math.max(0, hk.v - vWant) * HAWK.ZOOM_K + lift;
      const accel = hk.v > vWant ? 2.4 + 0.3 * Math.max(0, hk.vz) : 2.6;
      hk.v += clamp(vWant - hk.v, -accel * dt, accel * dt);
      hk.vz += (vzWant - hk.vz) * clamp(dt / 0.55, 0, 1);
    }
    // What the wings carry: the turn's share, and the pull out of a dive.
    const pull = dt > 0 ? (hk.vz - vzWas) / dt / 9.81 : 0;
    hk.load += (clamp(bankLoad + Math.max(0, pull) * 1.5, 0.4, 3) * (1 - hk.stoop) - hk.load) * clamp(dt * 6, 0, 1);
    alt += hk.vz * dt;
    if (alt >= HAWK.ALT_MAX) { alt = HAWK.ALT_MAX; hk.vz = Math.min(hk.vz, 0); }
    speed = hk.v;
    const along = Math.sqrt(Math.max(hk.v * hk.v - hk.vz * hk.vz, 9));
    pos = destination(pos.lat, pos.lng, bearing, along * dt);

    const floor = groundAt(pos.lat, pos.lng);
    const over = alt - floor;

    // The end of a stoop. On the prey, it is caught; anywhere else the eagle
    // opens its wings a wing's length over the ground and keeps its speed.
    if (hk.stoop > 0.4 && hk.vz < -4 && over < Math.max(HAWK.PULL_OUT, -hk.vz * 0.22)) {
      const { q, d } = preyNear(pos.lat, pos.lng);
      if (q && d < HAWK.STRIKE_R + over) {
        q.gone = true;
        hk.caught++;
        hk.strike = 1.1;
        hk.carry = 6;
        hk.stamina = 1;
        Engine.cry('kek', 0.9);
        say(`תפסת ${q.kind.name}!`, 2800, 'good');
      } else {
        hk.missed++;
        if (!hk.told.miss) { hk.told.miss = true; say('החטאה. מרכז המסך הוא המקום שבו תנחת הצלילה', 3600); }
      }
      hk.stoopLock = true;
      hk.stoop = Math.min(hk.stoop, 0.25);
      hk.vz = Math.max(hk.vz, 2.5);
      alt = Math.max(alt, floor + HAWK.ALT_MIN);
      throttle = hk.stamina;
      return 0;
    }

    // The ground, or a roof. An eagle that comes down to it lands on it:
    // there is no crash in a bird, only a hard arrival.
    if (floor > 0 && alt < floor - 1.5) {
      // Into a wall, below the roof: it is carried up and over, onto it.
      alt = floor + HAWK.PERCH;
      hk.vz = 0;
    }
    if (alt <= floor + HAWK.PERCH + 0.02 || (over <= HAWK.ALT_MIN && hk.vz <= 0 && !beating && hk.v < HAWK.V_GLIDE + 1.5)) {
      alt = floor + HAWK.PERCH;
      hk.perched = true;
      hk.lands++;
      hk.v = 0; hk.vz = 0; hk.stoop = 0; hk.flap = 0;
      speed = 0;
      say(floor > 0 ? 'נחת על גג. מנפנפים כדי להמריא' : 'נחת. מנפנפים כדי להמריא', 2600);
    } else if (over < HAWK.ALT_MIN) {
      // Skimming: the ground is held off while there is speed or a beat.
      alt = floor + HAWK.ALT_MIN;
      hk.vz = Math.max(hk.vz, 0);
    }
    throttle = hk.stamina;
    return 0;
  }

  /* ---------- the luck dragon's flight ---------- */

  /** Falkor, one frame. */
  function falkorControls(dt, now) {
    fk.t += dt;
    const { turnIn, my } = readStick(now);
    const turn = clamp(turnIn + (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0), -1, 1);
    // Up is up: the cursor over the middle of the screen, the up arrow, W,
    // or a finger pushed up the screen.
    const keyClimb = (keys.has('ArrowUp') || keys.has('KeyW') ? 1 : 0) - (keys.has('ArrowDown') || keys.has('KeyS') ? 1 : 0);
    const climbIn = clamp((canRoll ? -my : 0) + keyClimb + (touchVent ? 1 : 0) - (touchBurn ? 1 : 0), -1, 1);
    if (fk.launch > 0) fk.launch -= dt;
    const go = hold || touchHold || keys.has('Space') || fk.launch > 0;
    if (go && !fk.boostWas && fk.launch <= 0) Engine.chime();
    fk.boostWas = go;
    fk.boost += ((go ? 1 : 0) - fk.boost) * clamp(dt * 2.5, 0, 1);

    const vWant = go ? FALKOR.V_FAST : FALKOR.V_CRUISE;
    fk.v += clamp(vWant - fk.v, -FALKOR.DEC * dt, FALKOR.ACC * dt);

    // The turn: a long animal's, wider the faster he goes; and he leans
    // into it by as much as it is a turn.
    const rate = turn * FALKOR.YAW * Math.sqrt(FALKOR.V_CRUISE / Math.max(fk.v, 12));
    bank += (clamp(rate * FALKOR.BANK_K, -FALKOR.BANK_MAX, FALKOR.BANK_MAX) - bank) * clamp(dt / FALKOR.BANK_T, 0, 1);
    fk.camBank = bank * FALKOR.CAM_BANK;
    bearing = (bearing + rate * dt + 360) % 360;

    // Up and down. Luck is what is under him: within EASE_H of the ground
    // or a roof he can be pointed down less and less, at ALT_MIN not at
    // all, and anything that rises in front of him lifts him over it.
    // What is under him is also what is just ahead of him, along the line he
    // is on and nowhere else: so a street can be flown down at window height
    // between its houses, which is the film's flight, and a house he is
    // turned towards is risen over before he reaches it.
    let under = groundAt(pos.lat, pos.lng);
    for (const secs of [0.3, 0.7, 1.2]) {
      const a = destination(pos.lat, pos.lng, bearing, fk.v * secs);
      under = Math.max(under, groundAt(a.lat, a.lng));
    }
    const floor = under + FALKOR.ALT_MIN;
    const room = clamp((alt - floor) / FALKOR.EASE_H, 0, 1);
    let want = climbIn * FALKOR.CLIMB * RAD;
    if (want < 0) want *= room;
    if (alt < floor) want = Math.max(want, clamp((floor - alt) / 6, 0.15, 1) * FALKOR.CLIMB * RAD);
    if (alt >= FALKOR.ALT_MAX) want = Math.min(want, 0);
    fk.gamma += (want - fk.gamma) * clamp(dt / FALKOR.GAMMA_T, 0, 1);
    alt += fk.v * Math.sin(fk.gamma) * dt;
    if (alt < floor - 3) alt += (floor - 3 - alt) * clamp(dt * 6, 0, 1);   // a wall met head on: up and over, quickly
    alt = clamp(alt, 2, FALKOR.ALT_MAX);
    speed = fk.v;
    pos = destination(pos.lat, pos.lng, bearing, fk.v * Math.cos(fk.gamma) * dt);

    // The eyes follow where he is going.
    const trimWant = clamp(fk.gamma / RAD * FALKOR.LOOK_K, -FALKOR.CLIMB, 5);
    pitchTrim += (trimWant - pitchTrim) * clamp(dt / 0.4, 0, 1);
    throttle = clamp((fk.v - FALKOR.V_CRUISE) / (FALKOR.V_FAST - FALKOR.V_CRUISE), 0, 1);
    return 0;
  }

  /** The dragon as a thing you can see (falkor.js). Made on the first
   *  flight, as the basket and the eagle are, with the same three.js. */
  function useFalkorRig() {
    if (typeof Falkor === 'undefined' || typeof Balloon === 'undefined' || bare) return Promise.resolve();
    return Balloon.load().then(() => {
      if (!on || craft !== 'falkor' || bare) return;
      if (!fr.rig) fr.rig = Falkor.makeRig(Balloon.three(), fr.canvas);
      fr.canvas.hidden = false;
      fr.rig.resize(innerWidth, innerHeight, Math.min(devicePixelRatio || 1, PIXEL_CAP));
      paintFalkor(0);
    }).catch((err) => console.error('falkor: the dragon did not load, flying without him', err));
  }

  function paintFalkor(dt) {
    if (!fr.rig || fr.canvas.hidden) return;
    fr.rig.update({ speed: fk.v, bearing, gamma: fk.gamma, bank, roll: bank - fk.camBank, boost: fk.boost, view: fk.view }, dt);
    fr.rig.render();
  }

  /** C: from the air behind him, or from the rider's seat. */
  function falkorView() {
    if (!on || craft !== 'falkor') return;
    fk.view = fk.view ? 0 : 1;
    try { localStorage.setItem('dk.fly.falkorView', String(fk.view)); } catch (_) { /* fine */ }
    say(fk.view ? 'מהמושב של הרוכב' : 'מהאוויר שמאחוריו', 1600);
  }

  /** The hawk as a thing you can see: its head ahead of you and a wing on
   *  either side (raptor.js). Made on the first flight, as the basket is,
   *  with the same three.js; if that cannot be had, the flight is the same
   *  flight with nothing of the bird in it. */
  function useHawkRig() {
    if (typeof Raptor === 'undefined' || typeof Balloon === 'undefined' || bare) return Promise.resolve();
    return Balloon.load().then(() => {
      if (!on || craft !== 'hawk' || bare) return;
      if (!hr.rig) hr.rig = Raptor.makeHawkRig(Balloon.three(), hr.canvas);
      hr.canvas.hidden = false;
      hr.rig.resize(innerWidth, innerHeight, Math.min(devicePixelRatio || 1, PIXEL_CAP));
      paintHawk(0);
    }).catch((err) => console.error('hawk: the bird did not load, flying without it', err));
  }

  /** One frame of the bird: what the flight is doing, for it to show. */
  function paintHawk(dt) {
    if (!hr.rig || hr.canvas.hidden) return;
    const struck = hr.rig.update({
      flap: flying ? hk.flap : 1, stoop: hk.stoop, bank, roll: bank - hk.camBank, bankRate: hk.bankRate, turn: hk.turn,
      speed: hk.v, load: hk.load, bearing, perched: hk.perched,
      strike: clamp(hk.strike / 0.5, 0, 1), carry: hk.carry > 0,
      look: pitchTrim >= 0 ? pitchTrim / HAWK.LOOK_UP : pitchTrim / HAWK.LOOK_DOWN
    }, dt);
    if (struck) Engine.flap();
    // Through the fovea there is no bird: the eye is past its own beak.
    hr.canvas.style.opacity = (1 - hk.zoomK).toFixed(2);
    hr.rig.render();
  }

  /* ---------- the bike's flight ----------
   *
   * fable's main.js, the part of it that reads the hands and moves the
   * world: the levers are ramped, the physics is stepped at its own 120 Hz
   * under the frame rate, the mesh and the flames follow, and the chase
   * camera decides where the map should look. The map is then asked for
   * exactly that (bikePose), and when it has drawn it, the scene is drawn
   * over it from the same place (onMapRender).
   *
   * The mouse is fable's touch joystick in the other hand: both axes lean
   * the rider, the button is the throttle grip held open, and the arrows do
   * the same for whoever prefers them. Everything else is a key, and the
   * keys are fable's. */

  /** A line across the middle of the screen for a couple of seconds: what
   *  just happened, in words. */
  function say(text, ms = BIKE.MSG_MS, cls = '') {
    if (!elMsg) return;
    bk.msg = text;
    bk.msgUntil = performance.now() + ms;
    elMsg.textContent = text;
    elMsg.className = 'fly-msg show ' + cls;
  }

  const CRASH_TEXT = {
    ground: 'ריסוק! פגיעה חזקה מדי בקרקע',
    flip: 'התהפכות!'
  };

  /** One reaction-thruster pulse: a fixed bit of impulse, and its chuff. */
  function bikePulse(which) {
    if (!bk.rig || paused) return;
    if (bk.rig.phys.firePulse(which)) Engine.pulse();
  }

  /** The rig of the chosen model, made on its first ride, on a canvas of
   *  its own. */
  function useRig() {
    const m = bk.model;
    if (!bk.canvases.hog) bk.canvases.hog = el('fly-bike');
    for (const k of MODELS) {
      if (bk.canvases[k]) continue;
      const c = bk.canvases.hog.cloneNode(false);
      c.id = 'fly-bike-' + k;
      c.hidden = true;
      bk.canvases.hog.after(c);
      bk.canvases[k] = c;
    }
    for (const k of MODELS) bk.canvases[k].hidden = k !== m;
    bk.canvas = bk.canvases[m];
    if (!bk.rigs[m]) bk.rigs[m] = bikeLib().makeRig(bk.canvas);
    bk.rig = bk.rigs[m];
    document.body.classList.toggle('fly-f5', m === 'f5');
    document.body.classList.toggle('fly-car', m === 'car');
    if (elModel) {
      elModel.querySelector('b').textContent = m === 'f5' ? 'F-5' : 'HOG';
      elModel.hidden = m === 'car';     // the car is not one of the two this swaps
    }
  }

  /** The bike's code, for the model chosen. If the F-5 cannot be had (it is
   *  imported from FÖHN's own folder), the first bike flies instead. */
  function loadBike() {
    if (bk.model === 'hog') return Bike.load();
    const was = bk.model;
    return bikeLib().load().catch((err) => {
      console.error(`bike: the ${was} did not load, flying the first bike`, err);
      bk.model = 'hog';
      bk.fellBack = was;
      return Bike.load();
    });
  }

  /** N, or the model button: the other bike, standing where this one is. */
  function bikeSwap() {
    if (!on || craft !== 'bike' || !bk.rig || bk.swapping || bk.model === 'car') return;
    const to = bk.model === 'f5' ? 'hog' : 'f5';
    const lib = bikeLib(to);
    bk.swapping = true;
    lib.load().then(() => {
      bk.swapping = false;
      if (!on || craft !== 'bike' || !bk.rig) return;
      const { x, z } = bk.rig.phys.pos;
      bk.model = to;
      try { localStorage.setItem(KEY_MODEL, to); } catch (_) { /* fine */ }
      useRig();
      fitFrame();
      bk.rig.setCamMode(bk.cam);
      bk.rig.place(x, z, lib.yawFor(bearing));
      bk.lever = 0;
      bk.grip = false;
      say(to === 'f5' ? 'F-5: האופנוע החדש, מ־FÖHN' : 'FLYING HOG', 2400);
    }).catch((err) => {
      bk.swapping = false;
      console.error('bike: swap failed', err);
      say('הדגם השני לא נטען. בדוק את החיבור', 2600);
    });
  }

  function bikeAssist() {
    if (!bk.rig) return;
    if (bk.model === 'f5') {
      say('ב־F-5 מחשב הטיסה תמיד פועל: בלי כנפיים ובלי גלגלים, הוא מה שמחזיק אותו באוויר', 3000);
      return;
    }
    if (bk.model === 'car') {
      say('במכונית מחשב הטיסה תמיד פועל: הוא מחלק את האוויר בין חמשת הנחירים', 3000);
      return;
    }
    const p = bk.rig.phys;
    p.assist = !p.assist;
    say(p.assist ? 'מחשב טיסה: פועל. הגובה נשמר אוטומטית'
                 : 'מחשב טיסה: כבוי. שליטה ידנית מלאה, E/D הם עוצמת העילוי');
  }

  /** R: level the bike where it is. fable resets to its pad; here there is
   *  no pad, and the thing you want back after a tumble is the horizon, not
   *  the take-off point. */
  function bikeLevel() {
    if (!bk.rig || paused) return;
    bk.rig.phys.level();
    say('יישור', 900);
  }

  /** C: the chase camera, or the rider's eyes. The frame changes with it -
   *  the rider's-eye camera rolls all the way and gets the jet's square. */
  function bikeCamera() {
    if (!bk.rig) return;
    bk.cam = bk.cam ? 0 : 1;
    bk.rig.setCamMode(bk.cam);
    bk.camRoll = 0;
    fitFrame();
    say(bk.cam ? (bk.model === 'car' ? 'מתוך המכונית' : 'מהאוכף') : (bk.model === 'car' ? 'מבט מאחור' : 'מצלמת מעקב'), 900);
  }

  /** The bike, one frame. Sets pos, alt, bearing and speed from the
   *  physics for the reveal and the instruments, and leaves the camera it
   *  wants in bk.want. Returns the afterburner, for the glow. */
  function bikeControls(dt, now) {
    const rig = bk.rig, p = rig.phys;
    const { held, turnIn, pitchIn } = readStick(now);

    // fable's applyInput, with the lever between the hand and the engine.
    // W winds the lever up while held and S winds it down, and it stays
    // where it is let go, so a cruise is set once: fable's grip. The mouse
    // button is the jet's: held it winds the lever up, released the lever
    // winds itself down, because that is what the button means in this
    // mode and a bike that ran on after the hand let go would be the one
    // aircraft here that did. A photo under the cursor takes the mouse off
    // the button, or aiming at it would be a shove. S with the lever at
    // idle is the brake: the rider sits up into the wind.
    //
    // The lever's law is squared. fable's bike does 400 km/h flat out and
    // the moshava is four kilometres across; a linear lever put a walking
    // pace in its first twentieth and a highway in the rest. Squared, the
    // first half of the travel is 0 to 210 km/h and the top is still
    // fable's top, so a tap of W is a cruise and a held W is the whole
    // thing. Same reasoning as the F-16's throttle below its detent.
    const keyUp = keys.has('KeyW') || tb.throttleUp;
    const btnUp = hold && !held;
    if (keyUp) { bk.grip = false; bk.lever = clamp(bk.lever + dt * 1.1, 0, 1); }
    else if (btnUp) { bk.grip = true; bk.lever = clamp(bk.lever + dt * 1.1, 0, 1); }
    else if (bk.grip) bk.lever = clamp(bk.lever - dt * 1.5, 0, 1);
    const keyDown = keys.has('KeyS') || tb.throttleDown;
    if (keyDown) bk.lever = clamp(bk.lever - dt * 1.5, 0, 1);
    p.throttle = bk.lever * bk.lever;
    p.brake = keyDown && bk.lever <= 0.001;
    // E/D: with the flight computer on they command climb/descend (the
    // computer flies the lift nozzles); in manual mode they move the
    // collective directly.
    const upDown = (keys.has('KeyE') || tb.collUp ? 1 : 0) - (keys.has('KeyD') || tb.collDown ? 1 : 0);
    if (p.assist && p.autoLift) {
      p.vert += (upDown - p.vert) * Math.min(1, dt * 6);
    } else {
      p.vert = 0;
      if (upDown) p.collective = clamp(p.collective + upDown * dt * 0.55, 0, 1.25);
    }
    p.steer += (clamp(turnIn + tb.steer, -1, 1) - p.steer) * Math.min(1, dt * 8);
    p.pitch += (clamp(pitchIn + tb.pitch, -1, 1) - p.pitch) * Math.min(1, dt * 6);
    p.input.boostRear = keys.has('Space') || tb.boost;

    const crashReason = rig.advance(dt);
    if (crashReason) {
      bk.crashes++;
      bk.lever = 0;      // the wreck's throttle is not the next bike's
      bk.grip = false;
      Engine.crash();
      say(`${CRASH_TEXT[crashReason] || 'ריסוק'} · מתחילים מחדש כאן`, 2400, 'crash');
    }

    // Where the flyer is, for everything that is not the camera: the
    // reveal, the photos, the instruments. Bike frame z is south.
    const [lng, lat] = toLngLat(p.pos.x, -p.pos.z);
    pos = { lat, lng };
    alt = Math.max(0, p.pos.y);
    bearing = rig.heading();
    speed = p.vel.length();
    throttle = p.throttle;

    // The camera it wants; the map is asked for it in step, and the lean
    // follows the bank with a short lag so a wobble is not a shake.
    rig.wantCamera(dt, bk.want);
    const leanWant = bk.cam ? bk.want.roll : clamp(bk.want.roll * BIKE.ROLL_K, -BIKE.ROLL_MAX, BIKE.ROLL_MAX);
    bk.camRoll += angleDiff(leanWant, bk.camRoll) * clamp(dt / BIKE.ROLL_T, 0, 1);
    bk.camRoll = angleDiff(bk.camRoll, 0);
    return p.ab;
  }

  /** The map's view of the camera the bike wants: the point on the ground
   *  under the middle of the screen, and the zoom that puts the camera at
   *  its height. The look is clamped to what the map can do - it cannot
   *  look up, nor quite straight down - and the scene is later drawn from
   *  wherever the map actually went (mapCamera), so a clamp shows as the
   *  bike a little off centre and never as a bike floating off the ground. */
  function bikePose(w) {
    const brg = (Math.atan2(w.dx, -w.dz) / RAD + 360) % 360;
    const dip = Math.asin(clamp(-w.dy, -1, 1)) / RAD;          // degrees below the horizon
    const pitch = clamp(90 - dip, BIKE.PITCH_MIN, BIKE.PITCH_MAX);
    const camAlt = Math.max(w.y, 0.6);
    const [lng, lat] = toLngLat(w.x, -w.z);
    const c = destination(lat, lng, brg, camAlt * Math.tan(pitch * RAD));
    return { center: [c.lng, c.lat], zoom: zoomFor(camAlt, pitch, c.lat), bearing: brg, pitch };
  }

  /** After the map has drawn: the scene, from where the map's camera is,
   *  and the lean of the picture, both in the same frame as the tiles they
   *  have to agree with. Reading the camera back from the map rather than
   *  reusing what was asked for is what makes the bike sit on the ground
   *  through the take-off ease, when the map is between two views, and
   *  through any clamp the map applied on the way. */
  function onMapRender() {
    if (on && craft === 'jet') { if (!jt.drawn) jetPaint(); return; }
    if (!on || !bk.rig || craft !== 'bike') return;
    const c = mapCamera();
    bk.rig.setCamera(c.x, c.y, c.z, c.dx, c.dy, c.dz, bk.camRoll, c.vfov);
    bk.rig.render();
    const tf = `rotate(${(-bk.camRoll).toFixed(2)}deg)`;
    map.getContainer().style.transform = tf;
    worldEl.style.transform = tf;
    sky.style.transform = tf;
  }

  function step(now) {
    raf = requestAnimationFrame(step);
    const dt = clamp((now - last) / 1000, 0, 0.06);
    last = now;
    const isBal = craft === 'balloon';
    const isBike = craft === 'bike';
    const isJet = craft === 'jet';
    const isHawk = craft === 'hawk';
    const isFalkor = craft === 'falkor';
    // During the take-off ease the camera belongs to MapLibre, but the sky
    // still has to follow the horizon it is climbing towards - and the
    // balloon's burner is already lit, because that is what lifts it. The
    // bike sits on the ground with its nozzles idling while the camera
    // arrives, so its physics runs, hands off.
    if (!flying) {
      if (isJet) {
        // The cockpit is already around you as the map comes up to it.
        if ((frame++ & 1) === 0) Engine.set(0.5, 0, false);
        if (!jt.drawn) jetPaint();     // the map drew nothing since the last step
        jt.drawn = false;
        jetHead(dt);
        return;
      }
      if (isBal) {
        burn += (1 - burn) * clamp(8 * dt, 0, 1);
        if ((frame++ & 1) === 0) Engine.set(0, 1);
        paintRig(dt);
      } else if (isBike && bk.rig) {
        bk.rig.advance(dt);
        if ((frame++ & 1) === 0) Engine.setBike(bikePower(), 0);
      } else if (isHawk) {
        // Already beating as the picture rises to it.
        if ((frame++ & 1) === 0) Engine.setHawk(hk.v);
        paintHawk(dt);
      } else if (isFalkor) {
        if ((frame++ & 1) === 0) Engine.setHawk(fk.v * 0.7);
        paintFalkor(dt);
      }
      paintHud(map.getPitch());
      return;
    }

    // The stick's authority, coming in after it is taken.
    stickGain = armed ? Math.min(1, stickGain + dt / ARM_T) : 0;

    // A photo open full-size holds everything where it is. The speed you had
    // is the speed you get back, because closing a picture is not landing.
    let burnWant = 0;
    if (!paused && !(isJet && jt.hold)) burnWant = isBal ? balloonControls(dt, now) : isBike ? bikeControls(dt, now) : isHawk ? hawkControls(dt, now) : isFalkor ? falkorControls(dt, now) : jetControls(dt, now);
    if (isJet) jetHead(dt);
    const pitch = isBike ? (bk.pose ? bk.pose.pitch : map.getPitch()) : isJet ? jetView().pitch : viewPitch();

    burn += (burnWant - burn) * clamp((burnWant > burn ? (isBal ? 14 : 6) : (isBal ? 8 : 3)) * dt, 0, 1);

    // Bank the picture. The map, the sky and the floating cards are rotated
    // together in CSS - they have to move as one or the photos slide off
    // their trails. Right wing down is a counter-clockwise picture. The
    // balloon's basket sways on a phone too, where the jet does not roll;
    // and the jet shakes through the transonic band on any device, which
    // is the buffet of the shocks forming and walking back over the wing.
    // The bike's lean is applied when the map has drawn (onMapRender), so
    // it lands in the same frame as the tiles it leans.
    if (!isBike && !isJet) {
      let tf = `rotate(${(-(isHawk ? hk.camBank : isFalkor ? fk.camBank : bank)).toFixed(2)}deg)`;
      if (!isBal && buffet > 0) {
        const a = buffet * buffet * 5;
        tf = `translate(${((Math.random() * 2 - 1) * a).toFixed(1)}px, ${((Math.random() * 2 - 1) * a).toFixed(1)}px) ` + tf;
      }
      if (canRoll || isBal || isHawk || isFalkor || buffet > 0 || shook) {
        map.getContainer().style.transform = tf;
        worldEl.style.transform = tf;
        sky.style.transform = tf;
        shook = buffet > 0;   // one more frame after the band, to put the picture back
      }
    }

    if (isBike) {
      if (!paused) {
        bk.pose = bikePose(bk.want);
        map.jumpTo(bk.pose);
      }
    } else if (isJet) {
      // The map is given the pilot's eye. The cockpit is drawn when the map
      // draws (onMapRender), so the two land in one frame; if the map had
      // nothing new to draw, it is drawn here.
      if (!jt.drawn) jetPaint();       // the map drew nothing since the last step: the cockpit still lives
      jt.drawn = false;
      map.jumpTo(jetPose());
    } else {
      const ahead = destination(pos.lat, pos.lng, bearing, alt * Math.tan(pitch * RAD));
      map.jumpTo({
        center: [ahead.lng, ahead.lat],
        zoom: zoomFor(alt, pitch, ahead.lat),
        bearing,
        pitch
      });
    }

    // The reveal test is the expensive half and does not need every frame; the
    // positions of what it revealed do, or the cards swim behind the camera.
    tick -= dt;
    let fx, fy;
    if (tick <= 0) {
      tick = 0.11;
      ({ fx, fy } = recompute(pitch, now / 1000));
    } else {
      const f = focusPoint(pitch);
      [fx, fy] = toLocal(f.lat, f.lng);
      paintChips();   // on last frame's reveal: what was found has not changed,
    }                 // but where it is on the screen has
    paintCards(pitch, fx, fy);
    paintHud(pitch);
    if (isBal && !paused) paintRig(dt);
    if (isHawk && !paused) paintHawk(dt);
    if (isFalkor && !paused) paintFalkor(dt);

    // Every other frame is plenty for an automation timeline; the ramps are
    // smoothed on the audio thread anyway. The balloon's burner takes the
    // key and not the eased glow: a valve is open or it is not.
    if ((frame++ & 1) === 0) {
      if (isBal) Engine.set(0, paused ? 0 : burnWant);
      else if (isBike) Engine.setBike(paused ? 0.1 : bikePower(), paused ? 0 : speed);
      else if (isHawk) Engine.setHawk(paused ? 0 : hk.v);
      else if (isFalkor) Engine.setHawk(paused ? 0 : fk.v * 0.7);
      else {
        // The engine is heard by its compressor, and the air by the speed.
        const quiet = paused || jt.hold;
        const a = jt.ac;
        Engine.set(quiet ? 0.12 : clamp((a.rpm - 0.62) / 0.38 * 0.7 + 0.3 * a.tas / 400, 0, 1), quiet ? 0 : burn, sonic && !quiet);
      }
    }
  }

  const topSpeed = () => envelope(alt).top;

  /** The bike's jets as a share of full power, for its voice: fable's sum
   *  of the rear jet and the lift nozzles, weighted as fable weights them. */
  function bikePower() {
    const p = bk.rig.phys;
    return clamp(p.jetRear / 8400 * 1.2 + p.jetLift / 7800 * 0.8, 0, 1.6);
  }

  /** The vapour cone. In the low pressure behind a shock the air's water
   *  condenses, and for the second or two an aircraft spends going through
   *  Mach 1 in damp air it wears a disc of cloud, the famous photograph off
   *  the deck of a carrier. Here the disc forms around the camera and the
   *  shock sweeps back over it: a white ring that blooms from the middle of
   *  the screen and passes out of the frame. The animation is restarted by
   *  taking the class off and putting it back, with a reflow between, which
   *  is the one way CSS lets an animation be played twice. */
  function shockCone() {
    if (!coneEl) return;
    coneEl.classList.remove('go');
    void coneEl.offsetWidth;
    coneEl.classList.add('go');
  }

  function paintHud(pitch) {
    if (craft === 'jet') {
      // The jet's instruments are the aircraft's own, in the cockpit; what
      // is left out here is the name of what was found, and what the body
      // takes: the grey closing in from the edges under sustained g, the
      // red of a hard push.
      if (bk.msg && performance.now() > bk.msgUntil) { bk.msg = ''; elMsg.className = 'fly-msg'; }
      document.body.classList.toggle('fly-super', sonic);
      if (elGloc) {
        elGloc.style.opacity = jt.ac && jt.ac.crashed ? 1 : (jt.gInt * 0.97).toFixed(3);
        elGloc.classList.toggle('red', !!jt.red);
        elGloc.classList.toggle('boom', !!(jt.ac && jt.ac.crashed));
      }
      if (nearest && nearest.name) {
        elName.textContent = nearest.name;
        elName.hidden = false;
        elHint.hidden = false;
        elHint.classList.toggle('open', !mediaOf(nearest).length);
      } else { elName.hidden = true; elHint.hidden = true; }
      return;
    }
    // The sky is a band that ends exactly at the horizon, so the pale end of
    // its gradient always meets the ground rather than landing wherever a
    // fixed gradient happened to put it. It sits behind the map, so the seam
    // itself is never seen; the haze in front of the map covers where the far
    // tiles stop.
    //
    // Both are moved with a transform and never resized or repositioned: a
    // painted layer the size of the map that changes every frame has to be
    // rasterised again every frame, and when Chrome falls behind on that it
    // shows the unpainted parts as nothing at all. That was the flicker.
    const y = horizonY(pitch);
    hazeEl.style.transform = `translate3d(0, ${y.toFixed(1)}px, 0)`;
    band.style.transform = `translate3d(0, ${(y + 6 - BAND_H).toFixed(1)}px, 0)`;

    elAlt.textContent = `${Math.round(alt)} מ׳`;
    elSpeed.textContent = `${Math.round(Math.abs(speed) * 3.6)} קמ״ש`;
    if (craft !== 'bike') elThr.style.width = `${(throttle * 100).toFixed(0)}%`;
    paintCompass();

    if (bk.msg && performance.now() > bk.msgUntil) {
      bk.msg = '';
      elMsg.className = 'fly-msg';
    }

    if (craft === 'bike') {
      // fable's instruments: the vertical speed; the throttle and the lift
      // as two-layer bars, the fill being what the turbines are actually
      // doing and the mark what the lever asks, so the spool lag is seen;
      // the flight computer's state; and the boost.
      const p = bk.rig.phys;
      const v = p.vel.y;
      elVsi.textContent = `${v > 0.05 ? '▲' : v < -0.05 ? '▼' : '•'} ${Math.abs(v).toFixed(1)}`;
      // Both in the lever's units, so the fill arrives at the mark: the
      // engine's share is the lever squared, and here it is unsquared.
      elThr.style.width = `${(Math.sqrt(Math.min(1, p.spoolRear + p.ab * 0.2)) * 100).toFixed(0)}%`;
      elThrMark.style.insetInlineStart = `${(bk.lever * 100).toFixed(0)}%`;
      elLiftFill.style.width = `${(p.spoolLift / 1.25 * 100).toFixed(0)}%`;
      elLiftMark.style.insetInlineStart = `${(p.collective / 1.25 * 100).toFixed(0)}%`;
      elFc.textContent = p.assist ? 'פועל' : 'ידני';
      elFcG.classList.toggle('off', !p.assist);
      // The streaks are drawn over everything, and from the car's seat
      // everything includes the dashboard.
      rushEl.style.opacity = bk.model === 'car' && bk.cam ? 0 : clamp((speed / BIKE.RUSH_V - 0.35) * 0.55, 0, 0.3);
      // The burner is on the screen, in three dimensions, two metres behind
      // the saddle; the glow at the bottom is only its light on the ground.
      burnerEl.style.opacity = burn * 0.45;
    } else if (craft === 'balloon') {
      // A balloon pilot's instrument is the variometer: not where you are
      // but which way you are going, because by the time the altimeter
      // shows it the burn that fixes it is late. The bar is the envelope's
      // heat, cold blue below the mark that holds you and warm above it, so
      // the sink you are about to start is visible before it starts.
      const v = bal.vz;
      elVsi.textContent = `${v > 0.05 ? '▲' : v < -0.05 ? '▼' : '•'} ${Math.abs(v).toFixed(1)}`;
      elThr.style.background = bal.dT >= BAL.DT_EQ ? '#ffb066' : '#8ec3ff';
      rushEl.style.opacity = 0;
      // The flame is not steady, and neither is its light on the envelope.
      const flick = 0.78 + 0.22 * Math.abs(Math.sin(bal.t * 23) * Math.sin(bal.t * 7.3));
      burnerEl.style.opacity = burn * 0.9 * flick;
    } else if (craft === 'falkor') {
      const v = fk.v * Math.sin(fk.gamma);
      elVsi.textContent = `${v > 0.05 ? '▲' : v < -0.05 ? '▼' : '•'} ${Math.abs(v).toFixed(1)}`;
      elThr.style.background = '#ffe27a';
      rushEl.style.opacity = clamp((fk.v - 26) / 40, 0, 0.3);
      burnerEl.style.opacity = 0;
    } else if (craft === 'hawk') {
      // The variometer again, and for the same reason as in a glider: it is
      // how rising air is found. The bar is what is left in the wings.
      const v = hk.vz;
      elVsi.textContent = `${v > 0.05 ? '▲' : v < -0.05 ? '▼' : '•'} ${Math.abs(v).toFixed(1)}`;
      elVsiG.classList.toggle('lift', hk.lift > 0.8 && !hk.perched);
      elThr.style.background = hk.stamina > 0.25 ? '#a6d98a' : '#f0a24a';
      rushEl.style.opacity = clamp((hk.v - 17) / 40, 0, 0.3);
      burnerEl.style.opacity = 0;
      document.body.classList.toggle('fly-hawk-zoom', hk.zoomK > 0.5);
      if (elPrey && elPrey.textContent !== String(hk.caught)) elPrey.textContent = String(hk.caught);
    } else {
      rushEl.style.opacity = clamp((Math.abs(speed) / topSpeed() - 0.34) * 0.62, 0, 0.34);
      burnerEl.style.opacity = burn * 0.85;
      // The Mach number is the F-16's own instrument, and the one that says
      // where the boom is; the g is why the turn is slow when it is slow.
      elMach.textContent = mach.toFixed(2);
      elG.textContent = gee.toFixed(1);
      document.body.classList.toggle('fly-super', sonic);
    }
    document.body.classList.toggle('fly-burn', burn > 0.5);
    elBurn.hidden = burn < 0.5;

    if (nearest && nearest.name) {
      elName.textContent = nearest.name;
      elName.hidden = false;
      elHint.hidden = false;
      elHint.classList.toggle('open', !mediaOf(nearest).length);
    } else {
      elName.hidden = true;
      elHint.hidden = true;
    }
  }

  /* ---------- looking at one photo, or all of them ----------
   *
   * The viewer is a gallery of the item the card belongs to, not the one
   * picture: a trail with six photos and a video is one place, and having
   * flown to it you should be able to see all of it without landing. Videos
   * play in place. The flight is held, not stopped, while it is open. */

  function openShot(shot) {
    const list = mediaOf(shot.owner);
    let i = list.findIndex((p) => (shot.yt ? p.yt === shot.yt : (p.full || p.thumb) === shot.full));
    openGallery(shot.owner, list, i < 0 ? 0 : i);
  }

  function openGallery(owner, list, i) {
    if (!list.length) return;
    gal = { owner, list, i };
    paused = true;
    // The instruments go while a picture is being looked at. They report a
    // flight that is standing still, and their close button sits in the same
    // corner as the viewer's own - two crosses on top of each other, neither
    // of them obviously the one that closes what is in front of you.
    document.body.classList.add('fly-paused');
    viewer.dataset.item = owner.id;
    viewer.hidden = false;
    paintGallery();
  }

  /** Same lesson the app's lightbox learned: `src = ''` on an iframe resolves
   *  to this page and loads a second copy of the app inside the frame.
   *  about:blank is a real navigation away from YouTube, which is what
   *  actually stops the sound. */
  function blankVideo(vid) {
    if (vid.getAttribute('src')) vid.src = 'about:blank';
    vid.removeAttribute('src');
    vid.hidden = true;
  }

  function paintGallery() {
    const p = gal.list[gal.i];
    const img = viewer.querySelector('.fly-view-img');
    const vid = viewer.querySelector('.fly-view-video');
    if (p.yt) {
      img.hidden = true;
      img.removeAttribute('src');
      vid.hidden = false;
      // autoplay, because getting here took a deliberate press; nocookie so
      // that looking does not set a tracking cookie for somebody who never
      // pressed play.
      vid.src = 'https://www.youtube-nocookie.com/embed/'
        + encodeURIComponent(p.yt) + '?autoplay=1&rel=0';
    } else {
      blankVideo(vid);
      img.hidden = false;
      img.src = p.full || p.thumb;
    }
    viewer.querySelector('.fly-view-name').textContent = gal.owner.name;
    const cap = viewer.querySelector('.fly-view-cap');
    cap.textContent = p.cap || '';
    cap.hidden = !p.cap;
    const many = gal.list.length > 1;
    viewer.querySelector('.fly-view-count').textContent =
      many ? `${gal.i + 1} / ${gal.list.length}` : '';
    viewer.querySelector('.fly-view-prev').hidden = !many;
    viewer.querySelector('.fly-view-next').hidden = !many;
  }

  function stepGallery(d) {
    if (!gal) return;
    gal.i = (gal.i + d + gal.list.length) % gal.list.length;
    paintGallery();
  }

  function closeShot() {
    document.body.classList.remove('fly-paused');
    viewer.hidden = true;
    viewer.querySelector('.fly-view-img').removeAttribute('src');
    blankVideo(viewer.querySelector('.fly-view-video'));
    gal = null;
    paused = false;
    disarm();   // the cursor is on the close button, not on the stick
  }

  /** Enter: the pictures of what you are over, without landing. */
  function openNearest() {
    if (!nearest) return;
    const list = mediaOf(nearest);
    if (list.length) openGallery(nearest, list, 0);
    else leaveTo(nearest.id);
  }

  /** Land on an item: leave the mode and open its page. */
  function leaveTo(id) {
    if (!id) return;
    if (viewer && !viewer.hidden) closeShot();
    exit({ keepPlace: true });
    setTimeout(() => select(id), 320);
  }

  /* ---------- map layers ---------- */

  /** How a lit trail is drawn: a wide soft glow under a thin bright core. The
   *  trails view is the same pair with the glow nearly twice as wide and a
   *  deeper amber, and the core wider and white, so that a trail reads from
   *  across the screen and not only when you are on top of it. */
  function trailPaint(v) {
    const hard = v === 'trails';
    return {
      glow: {
        'line-color': hard ? '#ffb340' : '#ffd166',
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, hard ? 16 : 9, 18, hard ? 64 : 36],
        'line-blur': ['interpolate', ['linear'], ['zoom'], 13, hard ? 8 : 6, 18, hard ? 26 : 20],
        'line-opacity': ['get', 'h']
      },
      core: {
        'line-color': hard ? '#ffffff' : '#fffaea',
        'line-width': ['interpolate', ['linear'], ['zoom'], 13, hard ? 4 : 2.4, 18, hard ? 13 : 8],
        'line-opacity': ['get', 'g']
      }
    };
  }

  function addLayers() {
    if (!map.getSource('fly-trails')) {
      map.addSource('fly-trails', { type: 'geojson', data: EMPTY });
    }
    const paint = trailPaint(view);
    if (!map.getLayer('fly-trail-glow')) {
      map.addLayer({
        id: 'fly-trail-glow',
        type: 'line',
        source: 'fly-trails',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: paint.glow
      });
    }
    if (!map.getLayer('fly-trail-core')) {
      map.addLayer({
        id: 'fly-trail-core',
        type: 'line',
        source: 'fly-trails',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: paint.core
      });
    }
    addHawkLayers();
    prey.cell = '';
  }

  /* ---------- the view: what hangs over the ground ---------- */

  /** The views this flight can offer: without a trail in the world there is
   *  nothing for the trails view to light, and a position on the button
   *  that changes nothing is a broken button. */
  const viewsNow = () => (hasTrails ? VIEWS : VIEWS.slice(0, 2));

  function setView(v) {
    if (!VIEWS.includes(v)) return view;
    if (on && !viewsNow().includes(v)) v = 'clean';   // the nearest thing to what was asked
    view = v;
    try { localStorage.setItem(KEY_VIEW, v); } catch (_) { /* fine */ }
    if (on) applyView();
    return view;
  }

  function cycleView() {
    const opts = viewsNow();
    const i = opts.indexOf(view);
    return setView(opts[(i + 1) % opts.length]);
  }

  /** Put the flight into the current view: the photos and names that are
   *  not part of it go away, the trail layers take its paint, and the reveal
   *  is redone on the next frame so the glow changes now and not a tenth of
   *  a second later. The button shows where it is and what the next press
   *  brings. */
  function applyView() {
    if (view !== 'normal') for (const [, node] of cards) node.hidden = true;
    if (view === 'clean') for (const [, node] of chips) node.hidden = true;
    if (map && map.getLayer('fly-trail-core')) {
      const paint = trailPaint(view);
      for (const [k, val] of Object.entries(paint.glow)) map.setPaintProperty('fly-trail-glow', k, val);
      for (const [k, val] of Object.entries(paint.core)) map.setPaintProperty('fly-trail-core', k, val);
    }
    tick = 0;
    document.body.dataset.flyView = view;
    if (lookBtn) {
      const opts = viewsNow();
      const next = opts[(opts.indexOf(view) + 1) % opts.length];
      lookBtn.dataset.view = view;
      elLook.textContent = VIEW_NAME[view];
      lookBtn.setAttribute('aria-label', `תצוגה: ${VIEW_NAME[view]}. לחיצה: ${VIEW_NAME[next]}`);
      lookBtn.title = `${VIEW_NAME[view]}: ${VIEW_WHAT[view]}. לחיצה או V: ${VIEW_NAME[next]}`;
    }
  }

  function removeLayers() {
    for (const id of ['fly-trail-core', 'fly-trail-glow', 'fly-prey-dot', 'fly-prey-glint', 'fly-thermal']) {
      if (map.getLayer(id)) map.removeLayer(id);
    }
    for (const id of ['fly-trails', 'fly-prey', 'fly-thermals']) if (map.getSource(id)) map.removeSource(id);
  }

  /** Hide everything the app normally draws, and remember what was hidden so
   *  the way out puts back exactly what was there. Nothing is drawn until you
   *  find it - that is the whole mechanic, and a map with all 62 trails
   *  already on it has nothing left to discover.
   *
   *  Except the parcels (Ori, 26/9/2026): they are not something to find but
   *  the ground itself, cut up the way the plans cut it, and flying over the
   *  moshava with them on is how you see which parcel is which. So their grid
   *  keeps whatever it had - on if the layer is on, off if not.
   *
   *  Their numbers come in earlier than on the map. The map shows them from
   *  zoom 16.5, and the flight's camera sits at 16 and a bit - but at a pitch
   *  in the seventies the ground under the nose is far closer than the zoom
   *  says, and from 14 the near parcels were measured to carry their numbers
   *  at a readable size while the far ones thin out by themselves. Standing
   *  up, as the map draws them: laid flat on the ground they were tried too,
   *  and at that angle they shrink to specks. */
  const FLY_NUM_Z = 14;
  function hideOverlays() {
    const layers = [];
    const src = `grd-${Layers.PARCELS_ID}`;
    const num = `pgn-${Layers.PARCELS_ID}`;
    for (const layer of map.getStyle().layers) {
      // The model's houses, trees and streets are the ground itself.
      if (layer.id.startsWith('fly-') || layer.id.startsWith('m3d-') || layer.source === 'sat' || layer.source === src) continue;
      const vis = map.getLayoutProperty(layer.id, 'visibility');
      layers.push([layer.id, vis]);
      map.setLayoutProperty(layer.id, 'visibility', 'none');
    }
    const gl = map.getLayer(num);
    const numZoom = gl ? [gl.minzoom, gl.maxzoom] : null;
    if (gl) map.setLayerZoomRange(num, FLY_NUM_Z, gl.maxzoom === undefined ? 24 : gl.maxzoom);
    return { layers, num, numZoom };
  }

  function showOverlays(was) {
    for (const [id, vis] of was.layers) {
      if (!map.getLayer(id)) continue;
      map.setLayoutProperty(id, 'visibility', vis === undefined ? 'visible' : vis);
    }
    if (was.numZoom && map.getLayer(was.num)) {
      map.setLayerZoomRange(was.num, was.numZoom[0] === undefined ? 0 : was.numZoom[0],
        was.numZoom[1] === undefined ? 24 : was.numZoom[1]);
    }
  }

  /* ---------- input ---------- */

  /* Keyed on `code` and never on `key`: the layout here is Hebrew half the
   * time, and on a Hebrew layout `key` for the W position is 'ט'. `code` is
   * the physical key and is the same either way. */

  function onKeyDown(e) {
    if (!on) return;
    if (e.code === 'Escape') {
      e.preventDefault();
      if (!viewer.hidden) closeShot(); else exit();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (!viewer.hidden) {
      // The app's convention, RTL: left is onward.
      if (e.code === 'ArrowLeft') { e.preventDefault(); stepGallery(1); }
      else if (e.code === 'ArrowRight') { e.preventDefault(); stepGallery(-1); }
      return;
    }
    if (e.code === 'Enter') {
      e.preventDefault();
      if (e.shiftKey) leaveTo(nearest && nearest.id); else openNearest();
      return;
    }
    if (e.code === 'KeyM') { e.preventDefault(); setSound(Engine.toggle()); return; }
    if (e.code === 'KeyV') { e.preventDefault(); cycleView(); return; }
    if (e.code === 'KeyC' && craft === 'falkor') { e.preventDefault(); if (!e.repeat) falkorView(); return; }
    if (e.code === 'KeyB' && (craft === 'balloon' || craft === 'hawk' || craft === 'falkor')) { e.preventDefault(); if (!e.repeat) toggleBare(); return; }
    if (e.code === 'Digit3' && canModel()) { e.preventDefault(); if (!e.repeat) toggle3d(); return; }
    if (e.code === 'KeyR' && craft === 'balloon') { e.preventDefault(); if (!e.repeat) toggleBirds(); return; }
    if (craft === 'hawk') {
      if (e.code === 'KeyZ') { e.preventDefault(); hk.zoom = true; dismissIntro(); return; }
      if (e.code === 'KeyK') { e.preventDefault(); if (!e.repeat) Engine.cry('kek', 1); return; }
    }
    if (e.code === 'KeyH' || e.code === 'Slash') { e.preventDefault(); toggleIntro(); return; }
    if (craft === 'bike' && bk.rig) {
      // fable's one-shot keys. Not on repeat: a held Shift is one pulse, not
      // a stream of them, and the nozzle's own refractory gap agrees.
      const once = !e.repeat;
      switch (e.code) {
        case 'KeyZ': if (once) bikePulse('L'); e.preventDefault(); dismissIntro(); return;
        case 'KeyX': if (once) bikePulse('R'); e.preventDefault(); dismissIntro(); return;
        case 'ShiftLeft':
        case 'ShiftRight': if (once) bikePulse('C'); e.preventDefault(); dismissIntro(); return;
        case 'KeyT': if (once) bikeAssist(); e.preventDefault(); return;
        case 'KeyR': if (once) bikeLevel(); e.preventDefault(); return;
        case 'KeyC': if (once) bikeCamera(); e.preventDefault(); return;
        case 'KeyN': if (once) bikeSwap(); e.preventDefault(); return;
      }
    }
    if (craft === 'jet' && jt.ac) {
      const once = !e.repeat;
      switch (e.code) {
        case 'KeyG': if (once) jetGear(); e.preventDefault(); return;
        case 'KeyB': if (once) jetBoards(); e.preventDefault(); return;
        case 'KeyT': if (once) jetAuto(); e.preventDefault(); return;
        case 'KeyP': if (once) jetHold(); e.preventDefault(); return;
        case 'KeyC': if (once) jetMode(); e.preventDefault(); return;
        case 'KeyR': if (once) jetRecover(); e.preventDefault(); return;
        case 'KeyZ': jt.zoom = true; e.preventDefault(); return;
      }
    }
    if (/^(Key[WASDE]|Space|Arrow(Up|Down|Left|Right))$/.test(e.code)) {
      e.preventDefault();
      keys.add(e.code);
      dismissIntro();
      Engine.poke();   // a key is a gesture, for a context the browser left suspended
    }
  }

  function onKeyUp(e) {
    if (e.code === 'KeyZ') { jt.zoom = false; hk.zoom = false; }
    keys.delete(e.code);
  }

  /* The mouse is the stick: where it sits is where the nose goes, no button
   * held. It is read on every move and turned into a position relative to the
   * middle of the screen; what it does with that position is decided in
   * `step`, which also knows when the cursor is busy being a cursor. */

  function onPointerMove(e) {
    if (!on || e.pointerType === 'touch') return;
    const hw = innerWidth / 2, hh = innerHeight / 2;
    // The take-off card goes on the first real movement of the mouse once
    // the aircraft is flying: a hand that moves the mouse wants to fly. Only
    // that card - the help reopened with ? was asked for, and stays until
    // it is put away.
    if (!intro.hidden && introTimer && flying) {
      if (mouse.in) introMoved += Math.abs(e.clientX - mouse.px) + Math.abs(e.clientY - mouse.py);
      if (introMoved > INTRO_MOVE) dismissIntro();
    }
    if (jt.lookHold && craft === 'jet') {
      // The right button is held: the mouse is the head, not the stick.
      jt.lookWant.yaw = clamp(jt.lookWant.yaw + (e.movementX || 0) * 0.0042, -JET.LOOK_YAW * RAD, JET.LOOK_YAW * RAD);
      jt.lookWant.pitch = clamp(jt.lookWant.pitch - (e.movementY || 0) * 0.0042, -JET.LOOK_DOWN * RAD, JET.LOOK_UP * RAD);
      return;
    }
    mouse.px = e.clientX; mouse.py = e.clientY;
    mouse.nx = clamp((e.clientX - hw) / hw, -1, 1);
    mouse.ny = clamp((e.clientY - hh) / hh, -1, 1);
    mouse.in = true;
    if (!armed && intro.hidden && !paused) {
      armed = true;
      document.body.classList.remove('fly-unarmed');
    }
    const t = e.target;
    hover.hud = !!(t && t.closest && t.closest('.fly-hud button, .fly-view, .fly-intro, .fly-touch'));
    const card = t && t.closest ? t.closest('.fly-card') : null;
    if (card !== hover.card) {
      hover.card = card;
      hover.since = performance.now();
    }
  }

  // Out of the window is hands off the stick, and so is the window losing
  // focus; a cursor parked at the edge of the screen while you read something
  // else would otherwise fly you in circles.
  function onPointerLeave() {
    mouse.in = false;
    hover.card = null;
    hover.hud = false;
    hold = false;
    jt.lookHold = false;
    hk.zoom = false;
    disarm();
  }

  /* The button is the throttle. Only the main button, and only over open
   * ground: a press on a photo is a click, a press on a button is a button.
   * The release is taken from anywhere, because a finger that slid off the
   * window is still a finger that let go. */
  function onPointerDown(e) {
    if (on && craft === 'jet' && e.pointerType !== 'touch' && e.button === 2) {
      jt.lookHold = true;
      jt.lookWant.yaw = jt.look.yaw; jt.lookWant.pitch = jt.look.pitch;
      return;
    }
    if (on && craft === 'hawk' && e.pointerType !== 'touch' && e.button === 2) { hk.zoom = true; return; }
    if (!on || e.pointerType === 'touch' || e.button !== 0) return;
    const t = e.target;
    if (t && t.closest && t.closest('.fly-card, .fly-hud, .fly-view, .fly-intro, .fly-touch')) return;
    hold = true;
    Engine.poke();
  }

  function onPointerUp(e) { if (e && e.button === 2) { jt.lookHold = false; hk.zoom = false; } else hold = false; }

  /** The wheel is the throttle, for the jet: a notch is a twentieth of its travel. */
  function onWheel(e) {
    if (!on || craft !== 'jet' || !jt.ac || !viewer.hidden) return;
    if (e.target && e.target.closest && e.target.closest('.fly-intro, .fly-view')) return;
    e.preventDefault();
    jt.ac.lever = clamp(jt.ac.lever - Math.sign(e.deltaY) * 0.05, 0, 1);
    Engine.poke();
  }

  function disarm() {
    if (!canRoll) return;
    armed = false;
    document.body.classList.add('fly-unarmed');
  }

  function onBlur() {
    keys.clear();
    jt.zoom = false;
    hk.zoom = false;
    touchHold = false;
    touchBurn = false;
    touchVent = false;
    clearTouch();
    onPointerLeave();
  }

  function onClick(e) {
    const t = e.target;
    if (t && t.closest && t.closest('.fly-card, .fly-hud, .fly-view, .fly-intro')) return;
    dismissIntro();
    Engine.poke();
  }

  /* Touch: no keyboard to fly with, so a drag steers and holding the screen
   * is the throttle. Deliberately small - this mode is a desktop pleasure and
   * a phone should get something that works rather than a second control
   * scheme to learn. */
  let touch = null;

  function onTouchStart(e) {
    const tgt = e.target;
    if (tgt && tgt.closest && tgt.closest('.fly-card, .fly-hud, .fly-view, .fly-touch')) return;
    // The bike has fable's joystick and buttons (buildTouch); a finger on
    // open ground is not a lever there.
    if (craft === 'bike' || craft === 'jet') { dismissIntro(); Engine.poke(); return; }
    const t = e.touches[0];
    touch = { x: t.clientX, y: t.clientY, y0: t.clientY };
    touchHold = true;
    dismissIntro();
    Engine.poke();
  }

  function onTouchMove(e) {
    if (!touch) return;
    const t = e.touches[0];
    const dx = t.clientX - touch.x, dy = t.clientY - touch.y;
    touch.x = t.clientX; touch.y = t.clientY;
    bearing = (bearing - dx * 0.28 + 360) % 360;
    if (craft === 'balloon' || craft === 'hawk' || craft === 'falkor') {
      // The balloon's height is not a thing a finger can set; what it can do
      // is open the burner or the valve. A finger pulled well below where
      // it landed is the burner, pushed well above it the valve, and back
      // in the middle neither. For the hawk the finger on the screen beats
      // the wings, and pulled down it folds them: the stoop.
      const off = t.clientY - touch.y0;
      touchBurn = off > 40;
      touchVent = off < -40;
    } else if (Math.abs(dy) > 1) {
      alt = clamp(alt * (1 + dy * 0.004), ALT_MIN, ALT_MAX);
    }
  }

  function onTouchEnd() { touch = null; touchHold = false; touchBurn = false; touchVent = false; }

  /* fable's touch controls (touch.js there), for the bike on a phone: a
   * virtual joystick on the left for the lean - pull the knob down to
   * raise the nose, the yoke convention the arrows use - and on the right
   * hold-buttons for the throttle and for climb and descend, three pulse
   * buttons, the boost, and the camera, the flight computer and the
   * levelling as taps. Pointer Events, so it also works with a mouse for
   * testing. Built once with the rest of the DOM; CSS shows it only for
   * the bike on a coarse pointer. */
  function buildTouch(root) {
    const el = (cls, parent, tag = 'div') => {
      const d = document.createElement(tag);
      d.className = cls;
      parent.appendChild(d);
      return d;
    };
    touchEl = el('fly-touch', root);

    const joyBase = el('tjoy', touchEl);
    const joyKnob = el('tjoy-knob', joyBase);
    const JOY_R = 46;
    let joyId = null, joyCX = 0, joyCY = 0;
    const expo = (v) => 0.4 * v + 0.6 * v * Math.abs(v);   // fine authority near the centre
    function joyMove(e) {
      let dx = e.clientX - joyCX, dy = e.clientY - joyCY;
      const d = Math.hypot(dx, dy);
      if (d > JOY_R) { dx *= JOY_R / d; dy *= JOY_R / d; }
      joyKnob.style.transform = `translate(${dx}px, ${dy}px)`;
      tb.steer = expo(clamp(dx / JOY_R, -1, 1));
      tb.pitch = expo(clamp(dy / JOY_R, -1, 1));
    }
    function joyReset() {
      tb.steer = 0; tb.pitch = 0;
      joyKnob.style.transform = 'translate(0,0)';
    }
    joyBase.addEventListener('pointerdown', (e) => {
      joyId = e.pointerId;
      const r = joyBase.getBoundingClientRect();
      joyCX = r.left + r.width / 2; joyCY = r.top + r.height / 2;
      try { joyBase.setPointerCapture(joyId); } catch (_) { /* synthetic pointer */ }
      joyMove(e);
      dismissIntro();
      Engine.poke();
      e.preventDefault();
    });
    joyBase.addEventListener('pointermove', (e) => { if (e.pointerId === joyId) { joyMove(e); e.preventDefault(); } });
    const joyEnd = (e) => { if (e.pointerId === joyId) { joyId = null; joyReset(); } };
    joyBase.addEventListener('pointerup', joyEnd);
    joyBase.addEventListener('pointercancel', joyEnd);

    function holdBtn(cls, parent, label, onDown, onUp) {
      const b = el(cls, parent, 'button');
      b.type = 'button';
      b.textContent = label;
      b.addEventListener('pointerdown', (e) => {
        try { b.setPointerCapture(e.pointerId); } catch (_) { /* synthetic pointer */ }
        onDown();
        b.classList.add('active');
        dismissIntro();
        Engine.poke();
        e.preventDefault();
      });
      const release = () => { onUp(); b.classList.remove('active'); };
      b.addEventListener('pointerup', release);
      b.addEventListener('pointercancel', release);
      return b;
    }
    function tapBtn(cls, parent, label, fn) {
      const b = el(cls, parent, 'button');
      b.type = 'button';
      b.textContent = label;
      b.addEventListener('pointerdown', (e) => {
        fn();
        b.classList.add('active');
        setTimeout(() => b.classList.remove('active'), 160);
        e.preventDefault();
      });
      return b;
    }

    const side = el('tside', touchEl);
    const pair = el('tvert-pair', side);
    const thrBox = el('tvert', pair);
    el('tlabel', thrBox).textContent = 'מצערת';
    holdBtn('tbtn', thrBox, '▲', () => { tb.throttleUp = true; }, () => { tb.throttleUp = false; });
    holdBtn('tbtn', thrBox, '▼', () => { tb.throttleDown = true; }, () => { tb.throttleDown = false; });
    const colBox = el('tvert', pair);
    el('tlabel', colBox).textContent = 'גובה';
    holdBtn('tbtn', colBox, '▲', () => { tb.collUp = true; }, () => { tb.collUp = false; });
    holdBtn('tbtn', colBox, '▼', () => { tb.collDown = true; }, () => { tb.collDown = false; });
    const rollRow = el('troll', side);
    tapBtn('tbtn tsmall', rollRow, '↺', () => bikePulse('L'));
    tapBtn('tbtn tsmall', rollRow, '⬆', () => bikePulse('C'));
    tapBtn('tbtn tsmall', rollRow, '↻', () => bikePulse('R'));
    holdBtn('tboost', side, '🔥', () => { tb.boost = true; }, () => { tb.boost = false; });

    // The jet's own: gear, speed brakes, autopilot, the cockpit on and off.
    const jrow = el('tjet', side);
    tapBtn('tbtn tsmall', jrow, 'G', jetGear);
    tapBtn('tbtn tsmall', jrow, 'B', jetBoards);
    tapBtn('tbtn tsmall', jrow, 'AP', jetAuto);
    tapBtn('tbtn tsmall', jrow, '👁', jetMode);

    const menu = el('tmenu', touchEl);
    tapBtn('tbtn tsmall', menu, '📷', bikeCamera);
    tapBtn('tbtn tsmall', menu, 'T', bikeAssist);
    tapBtn('tbtn tsmall', menu, '⟲', bikeLevel);
  }

  function clearTouch() {
    tb.steer = 0; tb.pitch = 0;
    tb.throttleUp = tb.throttleDown = tb.collUp = tb.collDown = tb.boost = false;
  }

  function onVisibility() {
    if (!on) return;
    if (document.hidden) { Engine.stop(); keys.clear(); } else Engine.start();
  }

  // A right-click over the map is a slip of the hand, and a context menu
  // over a flight is the browser stepping in front of it.
  function onContextMenu(e) {
    if (on && !e.target.closest('.fly-view')) e.preventDefault();
  }

  function setSound(isOn) {
    if (!sndBtn) return;
    sndBtn.classList.toggle('off', !isOn);
    const what = craft === 'balloon' ? 'המבער' : craft === 'hawk' || craft === 'falkor' ? 'הרוח' : 'המנוע';   // the bike's is an engine too
    sndBtn.setAttribute('aria-label', isOn ? `השתקת ${what}` : 'הפעלת הצליל');
    sndBtn.title = isOn ? 'השתקה (M)' : 'צליל (M)';
  }

  /* ---------- intro ---------- */

  /* Set only for the take-off card, and cleared with it: onPointerMove reads
   * it to tell that card, which a moving mouse puts away, from the help
   * reopened with ?, which stays until it is closed. */
  let introTimer = null;

  function dismissIntro() {
    if (!intro || intro.hidden) return;
    intro.hidden = true;
    clearTimeout(introTimer);
    introTimer = null;
    disarm();
  }

  function toggleIntro() {
    intro.hidden = !intro.hidden;
    clearTimeout(introTimer);
    introTimer = null;
    if (intro.hidden) disarm();
  }

  /* ---------- the compass ----------
   *
   * A needle compass, the kind in a pocket: the dial is fixed with the top
   * being where you look, and the needle swings so that its red end points
   * north. (The first version was a card compass, the rose turning under a
   * fixed mark with letters on it; Ori asked for the needle and no big
   * letters.) Under it the heading in words, because "צפון־מערב" is read
   * at a glance and 315° is not. The balloon gets one thing more, a marker
   * on the rim for the way the wind is carrying you, since in a balloon
   * where you face and where you go are two different questions. */

  const WINDS = ['צפון', 'צפון־מזרח', 'מזרח', 'דרום־מזרח', 'דרום', 'דרום־מערב', 'מערב', 'צפון־מערב'];
  let elNeedle = null, elDrift = null, elHeading = null;
  let headingShown = -1;

  /** The tick marks of the dial: every ten degrees, longer every thirty,
   *  longest at the four quarters. */
  function compassTicks() {
    let out = '';
    for (let a = 0; a < 360; a += 10) {
      const k = a % 90 === 0 ? 'rose-tick quarter' : a % 30 === 0 ? 'rose-tick long' : 'rose-tick';
      const len = a % 90 === 0 ? -31 : a % 30 === 0 ? -34 : -37;
      out += `<line x1="0" y1="-41" x2="0" y2="${len}" class="${k}" transform="rotate(${a})"/>`;
    }
    return out;
  }

  function paintCompass() {
    elNeedle.setAttribute('transform', `rotate(${(-bearing).toFixed(1)})`);
    if (craft === 'balloon') elDrift.setAttribute('transform', `rotate(${angleDiff(bal.drift, bearing).toFixed(1)})`);
    // The bike's marker is the wind: where it blows to, relative to the
    // nose, because a hover drifts with it and the nose vanes into it.
    if (craft === 'bike' && bk.rig) {
      const W = bk.rig.phys.wind.W;
      const wb = Math.atan2(W.x, -W.z) / RAD;
      elDrift.setAttribute('transform', `rotate(${angleDiff(wb, bearing).toFixed(1)})`);
    }
    const deg = Math.round(bearing) % 360;
    if (deg !== headingShown) {
      headingShown = deg;
      elHeading.textContent = `${WINDS[Math.round(deg / 45) % 8]} ${deg}°`;
    }
  }

  /* ---------- entering and leaving ---------- */

  function buildDom() {
    if (root) return;
    root = document.createElement('div');
    root.className = 'fly-root';
    root.innerHTML = `
      <div class="fly-sky" id="fly-sky"><div class="fly-band" id="fly-band"></div></div>
      <div class="fly-world" id="fly-world"><div class="fly-haze" id="fly-haze"></div></div>
      <canvas class="fly-bike" id="fly-bike" hidden aria-hidden="true"></canvas>
      <canvas class="fly-bike fly-rig" id="fly-rig" hidden aria-hidden="true"></canvas>
      <canvas class="fly-bike fly-pit" id="fly-pit" hidden aria-hidden="true"></canvas>
      <canvas class="fly-bike fly-rig fly-hawk" id="fly-hawk" hidden aria-hidden="true"></canvas>
      <canvas class="fly-bike fly-rig fly-dragon" id="fly-falkor" hidden aria-hidden="true"></canvas>
      <div class="fly-gloc" id="fly-gloc" aria-hidden="true"></div>
      <div class="fly-rush" id="fly-rush"></div>
      <div class="fly-burner" id="fly-burner"></div>
      <div class="fly-cone" id="fly-cone" aria-hidden="true"></div>
      <div class="fly-vig"></div>
      <div class="fly-basket" aria-hidden="true"></div>
      <div class="fly-hud">
        <div class="fly-reticle" aria-hidden="true"></div>
        <div class="fly-readout">
          <span class="fly-gauge"><b id="fly-alt">—</b><i>גובה</i></span>
          <span class="fly-gauge" id="fly-vsi-g" hidden><b id="fly-vsi">—</b><i>מ׳/שנ׳ אנכי</i></span>
          <span class="fly-gauge"><b id="fly-speed">—</b><i>מהירות</i></span>
          <span class="fly-gauge mach" id="fly-mach-g"><b id="fly-mach">—</b><i>מאך</i></span>
          <span class="fly-gauge gee" id="fly-g-g"><b id="fly-g">—</b><i>g</i></span>
          <span class="fly-gauge fc" id="fly-fc-g" hidden><b id="fly-fc">פועל</b><i>מחשב טיסה</i></span>
          <span class="fly-gauge prey" id="fly-prey-g" hidden><b id="fly-prey">0</b><i>טרף</i></span>
          <span class="fly-gauge burn" id="fly-burn" hidden><b>מבער</b><i>אחורי</i></span>
        </div>
        <div class="fly-thr" aria-hidden="true"><i id="fly-thr-fill"></i><b id="fly-thr-mark" hidden></b></div>
        <div class="fly-thr fly-lift" id="fly-lift" aria-hidden="true" hidden><i id="fly-lift-fill"></i><b id="fly-lift-mark"></b></div>
        <p class="fly-msg" id="fly-msg" aria-live="polite"></p>
        <div class="fly-compass" id="fly-compass">
          <svg viewBox="-50 -50 100 100" aria-hidden="true">
            <circle r="41" class="rose-ring"/>
            ${compassTicks()}
            <g id="fly-needle">
              <path class="needle-n" d="M0,-35 L5.5,0 L-5.5,0 Z"/>
              <path class="needle-s" d="M0,35 L5.5,0 L-5.5,0 Z"/>
              <circle r="3.2" class="needle-pin"/>
            </g>
            <path id="fly-drift" class="rose-drift" d="M0,-45 l-5,-9 h10 z"/>
            <rect class="rose-lubber" x="-1.6" y="-45" width="3.2" height="10" rx="1"/>
          </svg>
          <b id="fly-heading" aria-live="off">—</b>
        </div>
        <button class="fly-x" id="fly-x" aria-label="יציאה ממצב תעופה">&times;</button>
        <button class="fly-help" id="fly-help" aria-label="מקשים">?</button>
        <button class="fly-snd" id="fly-snd" aria-label="השתקת המנוע">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path class="snd-body" d="M4 9v6h4l5 4V5L8 9H4z"/>
            <path class="snd-wave" d="M16 8.5a4.5 4.5 0 010 7M18.5 5.5a8.5 8.5 0 010 13" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
            <path class="snd-off" d="M16.5 9.5l5 5m0-5l-5 5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
          </svg>
        </button>
        <button class="fly-model" id="fly-model" hidden aria-label="החלפת אופנוע" title="החלפת אופנוע (N)">
          <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 8.5h14.5m0 0l-3.4-3.4m3.4 3.4l-3.4 3.4"/>
            <path d="M20 15.5H5.5m0 0l3.4-3.4m-3.4 3.4l3.4 3.4"/>
          </svg>
          <b>HOG</b>
        </button>
        <button class="fly-model fly-cab" id="fly-cab" hidden aria-label="מבט נקי: בלי הסל והמבער" title="מבט נקי: בלי הסל והמבער (B)">
          <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <g class="cab-on">
              <path d="M6 12.5h12l-1.3 6.2a1.6 1.6 0 01-1.6 1.3H8.9a1.6 1.6 0 01-1.6-1.3L6 12.5z"/>
              <path d="M5 12.5h14M9.5 12.5v7.4M14.5 12.5v7.4M7 16.2h10"/>
              <path d="M7.2 12.3L9.6 4M16.8 12.3L14.4 4M9 4h6"/>
            </g>
            <path class="cab-off" d="M3.5 3.5l17 17" stroke-width="2"/>
          </svg>
          <b>סל</b>
        </button>
        <button class="fly-model fly-opt fly-birds" id="fly-birds" hidden aria-label="עופות דורסים ליד הכדור" title="עופות דורסים ליד הכדור (R)">
          <svg viewBox="0 0 24 24" aria-hidden="true" fill="currentColor" stroke="none">
            <path class="opt-on" d="M12 9.2c1.6-2.6 4.6-4.2 9.5-4.6-1 2.2-2.3 3.6-3.9 4.5 1.2.1 2.2 0 3.1-.3-1.5 2.4-3.9 3.6-6.9 3.6l-.9 3.2 1.7 2.9h-5.2l1.7-2.9-.9-3.2c-3 0-5.4-1.200-6.9-3.6.9.3 1.900.4 3.1.3C4.800 8.200 3.500 6.800 2.500 4.600c4.900.4 7.900 2 9.500 4.600z"/>
            <path class="opt-off" d="M3.5 3.5l17 17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
          </svg>
          <b>עופות</b>
        </button>
        <button class="fly-model fly-opt fly-m3d" id="fly-m3d" hidden aria-label="המושבה כמודל תלת־ממדי" title="המושבה כמודל תלת־ממדי, או כצילום (3)">
          <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3.5 19.500V11l4.500-2.600 4.500 2.600v8.500"/>
            <path d="M12.500 19.500V6.500L16.500 4l4 2.500v13"/>
            <path d="M2.500 19.500h19M6.500 13.500h3M6.500 16.500h3M15.500 9h2M15.500 12h2M15.500 15h2"/>
          </svg>
          <b>צילום</b>
        </button>
        <button class="fly-look" id="fly-look" aria-label="תצוגה">
          <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <g class="look-normal">
              <rect x="3" y="5" width="18" height="14" rx="2.2"/>
              <circle cx="8.6" cy="9.6" r="1.6" fill="currentColor" stroke="none"/>
              <path d="M3.6 17.2l4.9-4.9 3.6 3.6 2.6-2.6 5.6 5.6"/>
            </g>
            <g class="look-clean">
              <path d="M8.2 5H19a2 2 0 012 2v9.2M16.2 19H5a2 2 0 01-2-2V7.6"/>
              <path d="M3.5 3.5l17 17" stroke-width="2"/>
            </g>
            <g class="look-trails">
              <path class="look-glow" d="M3.5 18.5C7 8 11 22 15 11.5S20 7.5 20.5 5.5" stroke-width="6" opacity=".38"/>
              <path d="M3.5 18.5C7 8 11 22 15 11.5S20 7.5 20.5 5.5" stroke-width="2.2"/>
            </g>
          </svg>
          <b id="fly-look-name">רגיל</b>
        </button>
        <div class="fly-found">
          <strong id="fly-name" hidden></strong>
          <span id="fly-hint" class="fly-hint" hidden>
            <span class="hint-media"><kbd>Enter</kbd> <span>לתמונות</span></span>
            <span class="hint-open"><kbd>⇧ Enter</kbd> <span>לפתיחה</span></span>
          </span>
        </div>
        <p class="fly-credit">Esri · Maxar · Earthstar Geographics · גובה: Mapzen / AWS</p>
      </div>
      <div class="fly-intro" id="fly-intro">
        <div class="fly-intro-card jet">
          <h2>מצב תעופה: F-16</h2>
          <p>אתה בתא הטייס של F-16 (בחיל האוויר: נץ, ברק וסופה) מעל פרדס חנה־כרכור, בגובה
             2,500 רגל ובמהירות 360 קשר. זה מדמה טיסה: למטוס יש כנף, מנוע ומשקל, והוא לא
             נעצר באוויר. ההגה לא מזיז הגאים אלא מבקש ממחשב הטיסה: משיכה היא g (עד 9),
             הצדה היא קצב גלגול. כשמרפים, המטוס ממשיך בנתיב שלו. כדי לפנות מגלגלים הצדה
             ומושכים. דרכי הקיצור נדלקות כשמתקרבים, והתמונות שלהן תלויות מעל השביל.</p>
          <p>ב־HUD (הזכוכית שמולך): משמאל המהירות בקשר, מימין הגובה ברגל (100 קשר = 185 קמ״ש,
             1,000 רגל = 305 מ׳), למטה הכיוון. העיגול עם הכנפיים הוא סמן נתיב הטיסה: לשם המטוס
             באמת טס. שימו אותו על האופק וטסים ישר. המעוין מסמן את השביל הקרוב, ו־X גדול
             מהבהב אומר למשוך מיד, הקרקע קרובה.</p>
          <ul class="fly-keys">
            <li><kbd class="wide">עכבר</kbd><span>ההגה: לצדדים גלגול, אליך (למטה) משיכה, ממך דחיפה. גם החצים</span></li>
            <li><kbd>W</kbd><kbd>S</kbd><span>מצערת, וגם גלגלת העכבר ולחיצה ארוכה. נשארת איפה שעזבת. מעל שני שלישים נדלק המבער</span></li>
            <li><kbd>A</kbd><kbd>D</kbd><span>דוושות: הגה כיוון, ועל הקרקע היגוי</span></li>
            <li><kbd>G</kbd><span>גלגלים</span></li>
            <li><kbd>B</kbd><span>בלמי אוויר</span></li>
            <li><kbd class="wide">רווח</kbd><span>בלמי גלגלים, על הקרקע</span></li>
            <li><kbd>T</kbd><span>טייס אוטומטי: שומר גובה והטיה. בהטיה הוא חג במעגל, וזו הדרך להסתכל על מקום</span></li>
            <li><kbd>P</kbd><span>הקפאת הטיסה</span></li>
            <li><kbd>R</kbd><span>חזרה לטיסה ישרה ובטוחה, מכל מצב</span></li>
            <li><kbd class="wide">כפתור ימני</kbd><span>להחזיק ולהזיז: מבט חופשי בתא ומחוצה לו</span></li>
            <li><kbd>Z</kbd><span>זום</span></li>
            <li><kbd>C</kbd><span>תא טייס מלא, או רק ה־HUD והנוף</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב (הטיסה מוקפאת בינתיים)</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי, שבילים</span></li>
            <li><kbd>M</kbd><span>המנוע</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה ותופסת את ההגה; <kbd>?</kbd> מחזיר אותו.
             נחיתה: גלגלים למטה, כ־140 קשר, שקיעה עדינה, וכל שדה פתוח הוא מסלול. המראה: מצערת מלאה,
             ומושכים ב־150 קשר. מתחת ל־130 קשר בערך הכנף כבר לא נושאת, ומחשב הטיסה לא ייתן למטוס
             להסתחרר אלא ישקע איתו.</p>
          <p class="fly-intro-touch">ג'ויסטיק משמאל הוא ההגה: לצדדים גלגול, למטה משיכה. מימין המצערת,
             ומתחתיה גלגלים (G), בלמי אוויר (B), טייס אוטומטי (AP) והסתרת תא הטייס.</p>
        </div>
        <div class="fly-intro-card falkor">
          <h2>פאלקור, דרקון המזל</h2>
          <p>אתה רוכב על פאלקור, דרקון המזל מ"הסיפור שאינו נגמר", מעל פרדס חנה־כרכור. אין לו
             כנפיים: הוא שוחה באוויר כמו דג במים, שלושה־עשר מטרים של קשקשי פנינה שמתפתלים
             בגלים, והגוף כולו הולך אחרי הראש. הוא דרקון מזל, ולכן אי אפשר להתרסק איתו: הקרקע
             והגגות חולפים מתחתיו בגובה בית, גם כשמכוונים אותו ישר אליהם. דרכי הקיצור נדלקות
             כשמתקרבים אליהן, והתמונות שלהן תלויות באוויר מעל השביל.</p>
          <ul class="fly-keys">
            <li><kbd class="wide">עכבר</kbd><span>לאן הראש פונה: לצדדים לפנייה, למעלה לטיפוס, למטה לירידה. הגוף בא אחריו</span></li>
            <li><kbd class="wide">לחיצה</kbd><span>דהרה, כל עוד הכפתור לחוץ: מ־80 קמ״ש ל־170. גם רווח. כשמרפים הוא חוזר לקצב שלו</span></li>
            <li><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd><span>אותו דבר במקשים; גם W, A, S, D</span></li>
            <li><kbd>C</kbd><span>המבט: מהאוויר שמאחוריו, שרואים את כולו מתפתל, או מהמושב של הרוכב, מאחורי האוזניים</span></li>
            <li><kbd>3</kbd><span>המושבה כמודל תלת־ממדי, עם הבתים והעצים, או כצילום לוויין</span></li>
            <li><kbd>B</kbd><span>מבט נקי: בלי פאלקור עצמו, רק הנוף</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי, שבילים</span></li>
            <li><kbd>M</kbd><span>הרוח</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה ותופסת את המושכות; <kbd>?</kbd> מחזיר אותו.
             כדאי לנסות את המודל התלת־ממדי (3) ולרדת לגובה הגגות: כך הוא טס בסרט, לאורך הרחוב.</p>
          <p class="fly-intro-touch">אצבע על המסך היא דהרה. גרירה לצדדים פונה, גרירה למעלה מטפסת,
             גרירה למטה יורדת. כפתור הדרקון למעלה מסתיר אותו, וכפתור הבניינים מחליף בין צילום
             הלוויין למודל התלת־ממדי.</p>
        </div>
        <div class="fly-intro-card hawk">
          <h2>נץ</h2>
          <p>אתה עיט ניצי, דורס גדול עם מוטת כנפיים של מטר ושני שלישים, דואה מעל פרדס חנה־כרכור.
             עיט כמעט לא מנפנף: הוא דואה, מחפש אוויר חם שעולה, וחג בתוכו כדי לטפס. בשדות מתחתיך
             מסתתר טרף: ארנבות, חוגלות ויונים. מגלים אותו בעין הנץ, וצוללים אליו מגבוה.</p>
          <ul class="fly-keys">
            <li><kbd class="wide">עכבר</kbd><span>לצדדים: הטיה ופנייה. למטה: להביט אל הקרקע, למעלה: אל האופק</span></li>
            <li><kbd>Z</kbd><span>עין הנץ: להחזיק, והמבט מתחדד פי שלושה. טרף שזז מנצנץ בטבעת בהירה. גם הכפתור הימני</span></li>
            <li><kbd>↓</kbd><span>צלילה: להחזיק. הכנפיים מתקפלות ונופלים לאורך קו המבט, כך שמרכז המסך הוא המקום שאליו תגיע. העכבר מכוון</span></li>
            <li><kbd class="wide">לחיצה</kbd><span>נפנוף, כל עוד הכפתור לחוץ: איטי, עמוק ומעייף. גם רווח או ↑. הפס למטה הוא הכוח שבכנפיים</span></li>
            <li><kbd>←</kbd><kbd>→</kbd><span>פנייה, גם A ו־D</span></li>
            <li><kbd>K</kbd><span>קריאה</span></li>
            <li><kbd>3</kbd><span>המושבה כמודל תלת־ממדי, או כצילום לוויין</span></li>
            <li><kbd>B</kbd><span>מבט נקי: בלי העיט עצמו, רק הנוף</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי, שבילים</span></li>
            <li><kbd>M</kbd><span>הרוח</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה; <kbd>?</kbd> מחזיר אותו.
             אוויר חם מסגיר את עצמו בכתם בהיר וקלוש על הקרקע, ובמד האנכי שנצבע ירוק.
             מי שפוגע בטרף תופס אותו, והארוחה ממלאת את הכוח. מי שמחטיא נשלף מהצלילה מעצמו, קרוב
             לקרקע, והמהירות מחזירה חלק מהגובה. מי שחג נמוך ולאט מעל טרף מבריח אותו.</p>
          <p class="fly-intro-touch">אצבע על המסך מנפנפת. גרירה לצדדים פונה, גרירה למטה מקפלת כנפיים
             לצלילה. כשמרימים את האצבע דואים. כפתור הנץ למעלה מסתיר את העיט עצמו, וכפתור
             הבניינים מחליף בין צילום הלוויין למודל התלת־ממדי.</p>
        </div>
        <div class="fly-intro-card balloon">
          <h2>כדור פורח</h2>
          <p>אתה נישא בשקט מעל פרדס חנה־כרכור. דרכי הקיצור נדלקות כשמתקרבים אליהן,
             והתמונות שלהן תלויות באוויר מעל השביל. הכדור מגיב באיחור של כמה שניות
             לכל דבר, אז מבעירים מעט, ומחכים.</p>
          <ul class="fly-keys">
            <li><kbd>↑</kbd><span>המבער. מחמם את האוויר, והכדור עולה אחרי כמה שניות וממשיך גם כשמרפים</span></li>
            <li><kbd>↓</kbd><span>פתח האוורור בקודקוד: משחרר אוויר חם, ויורדים</span></li>
            <li><kbd class="wide">לחיצה</kbd><span>הרוח: כל עוד הכפתור לחוץ נסחפים במלוא הרוח, וכשמשחררים היא נרגעת</span></li>
            <li><kbd class="wide">עכבר</kbd><span>לאן הסל פונה. הרוח מתיישרת אחריו, לאט</span></li>
            <li><kbd>W</kbd><kbd>S</kbd><span>W: להישען החוצה ולהביט מטה מעבר לדופן. S: להרים את הראש אל המבער ואל פנים הכדור</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי (בלי תמונות, כדי לראות את השטח), שבילים (מוארים חזק)</span></li>
            <li><kbd>B</kbd><span>מבט נקי: בלי הסל והמבער, רק הנוף. לחיצה נוספת מחזירה אותם</span></li>
            <li><kbd>3</kbd><span>המושבה כמודל תלת־ממדי, עם הבתים והעצים, או כצילום לוויין</span></li>
            <li><kbd>R</kbd><span>העופות הדורסים שחגים ליד הכדור ולפעמים נוחתים על שפת הסל: עם או בלי</span></li>
            <li><kbd>M</kbd><span>המבער</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה; <kbd>?</kbd> מחזיר אותו.
             הבערה קצרה כל עשרים שניות מחזיקה גובה. ככל שגבוה יותר, הרוח חזקה יותר.</p>
          <p class="fly-intro-touch">אצבע על המסך תופסת את הרוח. גרירה לצדדים פונה, גרירה למטה מבעירה,
             גרירה למעלה מאווררת. הכדור מגיב באיחור, אז מבעירים מעט ומחכים.
             כפתור הסל למעלה מסתיר את הסל והמבער, למבט נקי על הנוף. לידו כפתור העופות
             הדורסים, וכפתור הבניינים שמחליף בין צילום הלוויין למודל התלת־ממדי.</p>
        </div>
        <div class="fly-intro-card bike f5">
          <h2>אופנוע סילון: F-5</h2>
          <p>אתה על האוכף של ה־F-5, האופנוע של FÖHN, על הקרקע בפרדס חנה־כרכור. אין לו גלגלים
             ואין לו כנפיים: נחיר אחד מאחור וארבעה למטה, ומחשב טיסה שמחזיק אותו באוויר. אתה מבקש
             מהירות, פנייה וטיפוס, והוא עושה את השאר. אפשר לנחות על כל שביל, ואפשר להתרסק.
             דרכי הקיצור נדלקות כשמתקרבים אליהן, והתמונות שלהן תלויות באוויר מעל השביל.</p>
          <ul class="fly-keys">
            <li><kbd class="wide">עכבר</kbd><span>לצדדים לפנייה, למטה לטיפוס, למעלה לירידה</span></li>
            <li><kbd class="wide">לחיצה</kbd><span>מאיץ כל עוד הכפתור לחוץ; כשמשחררים מאט</span></li>
            <li><kbd>W</kbd><kbd>S</kbd><span>מנוף המהירות: נשאר איפה שעזבו. S כשהמנוף סגור הוא בלם</span></li>
            <li><kbd>E</kbd><kbd>D</kbd><span>עלייה וירידה. מהקרקע: E מרים, או פשוט W</span></li>
            <li><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd><span>אותו דבר במקשים; חץ למטה מטפס</span></li>
            <li><kbd class="wide">רווח</kbd><span>דחף־יתר</span></li>
            <li><kbd>Z</kbd><kbd>X</kbd><kbd class="wide">Shift</kbd><span>בעיטת צד שמאלה, ימינה, וניתור</span></li>
            <li><kbd>C</kbd><kbd>R</kbd><span>מצלמה, יישור</span></li>
            <li><kbd>N</kbd><span>חזרה לאופנוע הרגיל, FLYING HOG. גם בכפתור ⇄ למעלה</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי, שבילים</span></li>
            <li><kbd>M</kbd><span>המנוע</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה ותופסת את ההגה; <kbd>?</kbd> מחזיר אותו.
             הסמן במרכז המסך הוא טיסה ישרה. אחרי ריסוק מתחילים מאותו מקום.</p>
          <p class="fly-intro-touch">ג'ויסטיק משמאל: לצדדים פונה, למטה מטפס. מימין: מהירות, עלייה
             וירידה, בעיטות צד, ודחף־יתר. הכפתור ⇄ למעלה מחזיר לאופנוע הרגיל.</p>
        </div>
        <div class="fly-intro-card bike hog">
          <h2>אופנוע סילון: FLYING HOG</h2>
          <p>אתה על האוכף של אופנוע סילון מעופף, על הקרקע, בפרדס חנה־כרכור. אתה מטה את הגוף,
             ומחשב הטיסה מטיס בשבילך את צינורות העילוי: האופנוע טס לאן שהאף מצביע, ואף ישר
             שומר גובה לבד. אפשר לנחות על כל שביל, ואפשר להתרסק. דרכי הקיצור נדלקות
             כשמתקרבים אליהן, והתמונות שלהן תלויות באוויר מעל השביל.</p>
          <ul class="fly-keys">
            <li><kbd class="wide">עכבר</kbd><span>הטיית הגוף: לצדדים לפנייה, למטה להרמת האף, למעלה לצלילה</span></li>
            <li><kbd class="wide">לחיצה</kbd><span>המצערת, כל עוד הכפתור לחוץ; כשמשחררים היא נסגרת</span></li>
            <li><kbd>W</kbd><kbd>S</kbd><span>מנוף המצערת: נשאר איפה שעזבו. S כשהמצערת סגורה הוא בלם</span></li>
            <li><kbd>E</kbd><kbd>D</kbd><span>עלייה וירידה. מהקרקע: E מרים, ואז מצערת</span></li>
            <li><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd><span>הטיית הגוף במקשים; חץ למטה מרים את האף</span></li>
            <li><kbd class="wide">רווח</kbd><span>מבער אחורי</span></li>
            <li><kbd class="wide">Shift</kbd><kbd>Z</kbd><kbd>X</kbd><span>פולסים: ניתור, גלגול שמאלה, גלגול ימינה</span></li>
            <li><kbd>C</kbd><kbd>T</kbd><kbd>R</kbd><span>מצלמה, מחשב טיסה, יישור</span></li>
            <li><kbd>N</kbd><span>האופנוע החדש, F-5 מ־FÖHN, וחזרה. גם בכפתור ⇄ למעלה</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי, שבילים</span></li>
            <li><kbd>M</kbd><span>המנוע</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה ותופסת את ההגה; <kbd>?</kbd> מחזיר אותו.
             הסמן במרכז המסך הוא גוף ישר. פגיעה בקרקע מעל 40 קמ״ש היא ריסוק, ואחריו מתחילים
             מאותו מקום.</p>
          <p class="fly-intro-touch">ג'ויסטיק משמאל מטה את הגוף (למטה מרים את האף). מימין: מצערת,
             עלייה וירידה, שלושה פולסים, ומבער. הגובה נשמר אוטומטית.</p>
        </div>
        <div class="fly-intro-card bike car">
          <h2>מכונית מעופפת</h2>
          <p>אתה ברודסטר של טסלה, על הקרקע בפרדס חנה־כרכור. הרודסטר האמיתי מרחף כמה שניות
             על אוויר דחוס, ואז המכלים מתרוקנים. כאן כופפנו את המציאות: במקום המכלים יש לו ליבת
             ההיתוך של אופנוע ה־F-5, שמחממת אוויר ודוחפת אותו דרך ארבעה נחירים בפינות ונחירים
             מאחור. מחשב הטיסה מחלק ביניהם את האוויר: אתה מבקש מהירות, פנייה וטיפוס, והוא עושה
             את השאר. אפשר לנחות על כל שביל, ואפשר להתרסק. דרכי הקיצור נדלקות כשמתקרבים אליהן,
             והתמונות שלהן תלויות באוויר מעל השביל.</p>
          <ul class="fly-keys">
            <li><kbd>C</kbd><span>המבט: מאחור, שרואים את כל המכונית, או מתוך המכונית, מהמושב של הנהג</span></li>
            <li><kbd class="wide">עכבר</kbd><span>לצדדים לפנייה, למטה לטיפוס, למעלה לירידה</span></li>
            <li><kbd class="wide">לחיצה</kbd><span>מאיץ כל עוד הכפתור לחוץ; כשמשחררים מאט</span></li>
            <li><kbd>W</kbd><kbd>S</kbd><span>מנוף המהירות: נשאר איפה שעזבו. S כשהמנוף סגור הוא בלם</span></li>
            <li><kbd>E</kbd><kbd>D</kbd><span>עלייה וירידה. מהקרקע: E מרים, או פשוט W</span></li>
            <li><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd><span>אותו דבר במקשים; חץ למטה מטפס</span></li>
            <li><kbd class="wide">רווח</kbd><span>דחף־יתר</span></li>
            <li><kbd>Z</kbd><kbd>X</kbd><kbd class="wide">Shift</kbd><span>צעד הצידה שמאלה, ימינה, וניתור</span></li>
            <li><kbd>R</kbd><span>יישור</span></li>
            <li><kbd>Enter</kbd><span>התמונות של השביל הקרוב</span></li>
            <li><kbd>V</kbd><span>תצוגה: רגיל, נקי, שבילים</span></li>
            <li><kbd>M</kbd><span>המנוע</span></li>
            <li><kbd>Esc</kbd><span>יציאה</span></li>
          </ul>
          <p class="fly-intro-foot">הזזת העכבר סוגרת את הכרטיס הזה ותופסת את ההגה; <kbd>?</kbd> מחזיר אותו.
             הסמן במרכז המסך הוא טיסה ישרה. אחרי ריסוק מתחילים מאותו מקום.</p>
          <p class="fly-intro-touch">ג'ויסטיק משמאל: לצדדים פונה, למטה מטפס. מימין: מהירות, עלייה
             וירידה, צעדים הצידה, ודחף־יתר. כפתור המצלמה מחליף בין המבט מאחור למבט מתוך המכונית.</p>
        </div>
      </div>
      <div class="fly-view" id="fly-view" hidden>
        <button class="fly-view-x" aria-label="סגירה">&times;</button>
        <button class="fly-view-nav fly-view-prev" aria-label="הקודמת">&lsaquo;</button>
        <button class="fly-view-nav fly-view-next" aria-label="הבאה">&rsaquo;</button>
        <div class="fly-view-stage">
          <img class="fly-view-img" alt="" referrerpolicy="no-referrer">
          <iframe class="fly-view-video" hidden allow="autoplay; encrypted-media; picture-in-picture"
                  allowfullscreen referrerpolicy="strict-origin-when-cross-origin" title="סרטון"></iframe>
        </div>
        <div class="fly-view-foot">
          <strong class="fly-view-name"></strong>
          <span class="fly-view-cap"></span>
          <span class="fly-view-count"></span>
          <button class="fly-view-open">פתח את השביל</button>
        </div>
      </div>`;
    document.body.appendChild(root);

    sky = el('fly-sky');
    band = el('fly-band');
    worldEl = el('fly-world');
    hazeEl = el('fly-haze');
    rushEl = el('fly-rush');
    burnerEl = el('fly-burner');
    elAlt = el('fly-alt');
    elSpeed = el('fly-speed');
    elVsi = el('fly-vsi');
    elVsiG = el('fly-vsi-g');
    elMach = el('fly-mach');
    elMachG = el('fly-mach-g');
    elG = el('fly-g');
    elGG = el('fly-g-g');
    coneEl = el('fly-cone');
    elNeedle = el('fly-needle');
    elDrift = el('fly-drift');
    elHeading = el('fly-heading');
    elBurn = el('fly-burn');
    elThr = el('fly-thr-fill');
    elName = el('fly-name');
    elHint = el('fly-hint');
    sndBtn = el('fly-snd');
    lookBtn = el('fly-look');
    elLook = el('fly-look-name');
    intro = el('fly-intro');
    viewer = el('fly-view');
    elThrMark = el('fly-thr-mark');
    elLift = el('fly-lift');
    elLiftFill = el('fly-lift-fill');
    elLiftMark = el('fly-lift-mark');
    elFc = el('fly-fc');
    elFcG = el('fly-fc-g');
    elMsg = el('fly-msg');
    elModel = el('fly-model');
    elModel.addEventListener('click', (e) => { e.stopPropagation(); elModel.blur(); bikeSwap(); });
    elCab = el('fly-cab');
    elCab.addEventListener('click', (e) => { e.stopPropagation(); elCab.blur(); toggleBare(); });
    elPrey = el('fly-prey');
    elPreyG = el('fly-prey-g');
    elBirds = el('fly-birds');
    elBirds.addEventListener('click', (e) => { e.stopPropagation(); elBirds.blur(); toggleBirds(); });
    el3d = el('fly-m3d');
    el3d.addEventListener('click', (e) => { e.stopPropagation(); el3d.blur(); toggle3d(); });
    bk.canvas = el('fly-bike');
    br.canvas = el('fly-rig');
    jt.canvas = el('fly-pit');
    hr.canvas = el('fly-hawk');
    fr.canvas = el('fly-falkor');
    elGloc = el('fly-gloc');
    buildTouch(root);
    // The jet's HUD and panel live inside the instrument layer, over the
    // picture and under the buttons; built once, shown for the jet.

    el('fly-x').addEventListener('click', () => exit());
    el('fly-help').addEventListener('click', toggleIntro);
    sndBtn.addEventListener('click', () => setSound(Engine.toggle()));
    lookBtn.addEventListener('click', cycleView);
    intro.addEventListener('click', dismissIntro);
    viewer.querySelector('.fly-view-x').addEventListener('click', closeShot);
    viewer.querySelector('.fly-view-prev').addEventListener('click', () => stepGallery(-1));
    viewer.querySelector('.fly-view-next').addEventListener('click', () => stepGallery(1));
    viewer.querySelector('.fly-view-open').addEventListener('click', () => leaveTo(viewer.dataset.item));
    setSound(Engine.isOn());
  }

  function enter() {
    if (on || !map) return;
    buildDom();

    const c = map.getCenter();
    restore = {
      center: [c.lng, c.lat],
      zoom: map.getZoom(),
      bearing: map.getBearing(),
      pitch: map.getPitch(),
      fov: getFov(),
      base: baseIndex,
      dragPan: map.dragPan.isEnabled()
    };

    on = true;
    flying = false;
    paused = false;
    pos = { lat: c.lat, lng: c.lng };
    bearing = (map.getBearing() + 360) % 360;
    const isBal = craft === 'balloon';
    const isBike = craft === 'bike';
    const isHawk = craft === 'hawk';
    const isFalkor = craft === 'falkor';
    alt = isBal ? BAL.ALT_START : isBike ? 0.6 : isHawk ? HAWK.ALT_START : isFalkor ? FALKOR.ALT_START : ALT_START;
    speed = 0;
    throttle = 0;
    hold = false;
    yaw = 0;
    bank = 0;
    bankRate = 0;
    burn = 0;
    pitchTrim = 0;
    mach = 0;
    gee = 1;
    buffet = 0;
    sonic = false;
    booms = 0;
    shook = false;
    keys.clear();
    mouse.in = false;
    hover.card = null;
    hover.hud = false;
    touchHold = false;
    touchBurn = false;
    touchVent = false;
    armed = false;
    stickGain = 0;
    introMoved = 0;

    if (isBal) {
      // On the ground with a warm envelope that will not quite carry you:
      // the launch burn is what lifts you off, and it is already lit through
      // the take-off ease.
      bal.dT = BAL.DT_EQ - 6;
      bal.plume = 0;
      bal.vz = 0.8;
      bal.drift = bearing;
      bal.ride = BAL.RIDE_IDLE;
      bal.roll = 0; bal.rollV = 0;
      bal.pit = 0; bal.pitV = 0;
      bal.pvx = 0; bal.pvy = 0;
      bal.launch = 1.75 + BAL.LAUNCH;
      bal.burning = false;
      bal.venting = false;
      br.glance = 0;
      bal.t = 0;
      bal.seed = [];
      for (let i = 0; i < 5; i++) {
        bal.seed.push([Math.random() * 6.3, Math.random() * 6.3, Math.random() * 6.3]);
      }
    }
    if (isHawk) {
      // In the air and already beating: the first seconds of the climb are
      // done for you, as the balloon's first burn is.
      Object.assign(hk, {
        v: HAWK.V_GLIDE, vz: 1, flap: 1, stoop: 0, stamina: 1, perched: false, lift: 0,
        bankRate: 0, turn: 0, t: 0, launch: 1.75 + HAWK.LAUNCH, load: 1, camBank: 0,
        zoom: false, zoomK: 0, fov: VFOV, beatWas: true, stoopLock: false,
        strike: 0, carry: 0, caught: 0, missed: 0, lands: 0, told: {}
      });
      prey.list = []; prey.tick = 0; prey.cell = '';
    }
    if (isFalkor) {
      let view = fk.view;
      try { view = localStorage.getItem('dk.fly.falkorView') === '1' ? 1 : 0; } catch (_) { /* fine */ }
      Object.assign(fk, { v: FALKOR.V_CRUISE, gamma: 0.12, camBank: 0, boost: 0, boostWas: true, t: 0, launch: 1.75 + FALKOR.LAUNCH, view });
    }
    elPreyG.hidden = !isHawk;
    elPrey.textContent = '0';
    swapping = false;
    elBurn.querySelector('i').textContent = isBal ? 'דולק' : 'אחורי';
    elVsiG.hidden = !isBal && !isBike && !isHawk && !isFalkor;
    elVsiG.classList.remove('lift');
    elMachG.hidden = isBal || isBike || isHawk || isFalkor;
    elGG.hidden = isBal || isBike || isHawk || isFalkor;
    elFcG.hidden = !isBike;
    elModel.hidden = !isBike || bk.model === 'car';
    elCab.hidden = !isBal && !isHawk && !isFalkor;
    elLift.hidden = !isBike;
    elThrMark.hidden = !isBike;
    elMsg.className = 'fly-msg';
    bk.msg = '';
    bk.crashes = 0;
    bk.camRoll = 0;
    bk.pose = null;
    bk.lever = 0;
    bk.grip = false;
    clearTouch();
    coneEl.classList.remove('go');
    headingShown = -1;
    if (!isBal) elThr.style.background = '';
    setSound(Engine.isOn());

    document.body.classList.add('flying');
    document.body.classList.toggle('fly-balloon', isBal);
    document.body.classList.toggle('fly-bike', isBike);
    document.body.classList.toggle('fly-hawk', isHawk);
    document.body.classList.toggle('fly-falkor', isFalkor);
    const isJet = craft === 'jet';
    document.body.classList.toggle('fly-jet', isJet);
    document.body.classList.toggle('fly-jet-hud', isJet && jt.mode === 'hud');
    jt.hold = false; jt.lookHold = false; jt.zoom = false; jt.fov = JET.VFOV;
    jt.look.yaw = jt.lookWant.yaw = 0; jt.look.pitch = jt.lookWant.pitch = -12 * RAD;
    if (elGloc) elGloc.style.opacity = 0;
    applyBare(false);   // the class and the button; the rig itself is made below, with the take-off waiting on it
    paintOptions();

    // Full screen is asked for, never depended on: iOS refuses it outright and
    // the mode is perfectly good without it.
    if (document.documentElement.requestFullscreen && !document.fullscreenElement) {
      document.documentElement.requestFullscreen({ navigationUI: 'hide' }).catch(() => {});
    }

    map.dragPan.disable();
    map.scrollZoom.disable();
    map.doubleClickZoom.disable();
    map.keyboard.disable();
    map.touchZoomRotate.disable();
    map.dragRotate.disable();

    // The engine starts here, inside the click that opened the mode, because
    // that is the gesture the browser wants before it will let a page make a
    // sound. Started later, from a timer, it would stay silent.
    Engine.setMode(craft);
    Engine.start();

    const start = () => {
      fitFrame();
      disarm();
      restore.hidden = hideOverlays();

      // Terrain off, and this was measured rather than assumed. At a pitch in
      // the seventies the DEM mesh is seen almost edge-on, and since the tiles
      // stop at zoom 14 while the flight sits around 16 to 18, every triangle
      // is stretched over five zoom levels: the near half of the picture
      // becomes vertical smears of colour. Turning it off gave a clean
      // photograph of the moshava all the way to the horizon.
      //
      // Nothing is lost. Real relief here is 46 m across the whole moshava,
      // which at flying height is invisible; the sense of three dimensions
      // comes from the perspective, the motion, and the photos standing up out
      // of the ground - none of which need a height field.
      map.setTerrain(null);

      addLayers();
      buildWorld();
      // A trails view chosen on a flight that had trails, on one that has
      // none, becomes the clean view: the nearest thing to what was asked.
      if (view === 'trails' && !hasTrails) setView('clean'); else applyView();

      let target;
      if (isBike) {
        // The bike starts on the ground at the middle of the map, facing the
        // way the map faced, and the camera comes down to it. The map's
        // pitch ceiling goes up to the chase camera's, and its zoom ceiling
        // to a parked bike's; both go back on the way out.
        useRig();
        restore.maxPitch = map.getMaxPitch();
        restore.maxZoom = map.getMaxZoom();
        map.setMaxPitch(85);
        map.setMaxZoom(BIKE.ZOOM_MAX);
        fitFrame();   // again, now that there is a rig to size
        bk.rig.setCamMode(bk.cam);
        bk.rig.place(0, 0, bikeLib().yawFor(bearing));
        bk.rig.wantCamera(1 / 60, bk.want);
        bk.pose = bikePose(bk.want);
        target = bk.pose;
        map.on('render', onMapRender);
      } else if (isJet) {
        // The aircraft is put in the air where the map was, heading the way
        // the map faced, and the map's camera becomes the pilot's eye: free
        // of the ground, free to roll and to look above the horizon.
        const m = Viper.mod;
        if (!jt.ac) jt.ac = new m.F16();
        if (!jt.pit) jt.pit = m.makePit(jt.canvas);
        jt.canvas.hidden = false;
        jt.pit.setMode(jt.mode);
        jt.saved = { maxPitch: map.getMaxPitch(), maxZoom: map.getMaxZoom(), sky: map.getSky ? map.getSky() : undefined };
        map.setMaxPitch(180);
        map.setMaxZoom(24);
        map.setCenterClampedToGround(false);
        map.setSky({
          'sky-color': '#5e97da', 'horizon-color': '#dbe8f1', 'fog-color': '#d2dde2',
          'sky-horizon-blend': 0.85, 'horizon-fog-blend': 0.8, 'fog-ground-blend': 0.9, 'atmosphere-blend': 0
        });
        fitFrame();
        jetReset(false);
        alt = jt.ac.pos[1] + JET.EYE;
        target = jetPose();
        map.on('render', onMapRender);
      } else {
        if (isFalkor) {
          restore.maxPitch = map.getMaxPitch();
          restore.maxZoom = map.getMaxZoom();
          map.setMaxPitch(85);
          map.setMaxZoom(FALKOR.ZOOM_MAX);
        }
        if (isHawk) {
          // A hawk skims: the map is let tilt nearly to the horizon, and
          // zoom to where two metres over the ground is.
          restore.maxPitch = map.getMaxPitch();
          restore.maxZoom = map.getMaxZoom();
          map.setMaxPitch(85);
          map.setMaxZoom(HAWK.ZOOM_MAX);
        }
        const pitch = basePitch();
        const ahead = destination(pos.lat, pos.lng, bearing, alt * Math.tan(pitch * RAD));
        target = { center: [ahead.lng, ahead.lat], zoom: zoomFor(alt, pitch, ahead.lat), bearing, pitch };
      }

      // A take-off rather than a cut. The mode is a change of place as much as
      // a change of controls, and arriving at altitude in one frame reads as a
      // glitch where a rise reads as leaving the ground. The balloon's burner
      // lights as the rise begins.
      if (isBal) Engine.ignite();
      map.easeTo({ ...target, duration: 1700, essential: true });
      setTimeout(() => {
        if (!on) return;
        flying = true;
        last = performance.now();
        tick = 0;
      }, 1750);

      intro.hidden = false;
      introTimer = setTimeout(dismissIntro, 9000);
      if (isBike && bk.fellBack) {
        say(`${bk.fellBack === 'car' ? 'המכונית לא נטענה' : 'ה־F-5 לא נטען'}, טסים על האופנוע הרגיל`, 3200);
        bk.fellBack = false;
      }
      last = performance.now();
      raf = requestAnimationFrame(step);
    };

    // Satellite is not a preference here, it is the material: the mode is a
    // flight over a photograph of the place. The bike also waits for its
    // engine, Three.js, fetched on the first ride and kept; a fetch that
    // fails leaves the mode the way it came.
    // The balloon waits for its basket the same way, but not for long and
    // not on pain of anything: past two and a half seconds it takes off with
    // the flat rim, and the basket arrives when it arrives.
    const ready = isBike ? loadBike()
      : isBal ? Promise.race([useBalloonRig(), new Promise((res) => setTimeout(res, 2500))])
      : isHawk ? Promise.race([useHawkRig(), new Promise((res) => setTimeout(res, 2500))])
      : isFalkor ? Promise.race([useFalkorRig(), new Promise((res) => setTimeout(res, 2500))])
      : Viper.load();
    // The balloon and the hawk may be flown over the model instead of the
    // photograph (the 3 key, and the button); everything else is over the
    // photograph, as it always was.
    flyBase = wantBase();
    ready.then(() => {
      if (!on) return;
      if (baseIndex !== flyBase) {
        map.once('style.load', () => setTimeout(start, 60));
        setBasemap(flyBase);
      } else {
        setTimeout(start, 30);
      }
    }).catch((err) => {
      console.error('bike: three.js did not load', err);
      exit();
      alert(isBike ? 'האופנוע צריך ספרייה תלת־ממדית שלא נטענה. בדוק את החיבור ונסה שוב.' : 'תא הטייס של ה־F-16 לא נטען. בדוק את החיבור ונסה שוב.');
    });

    addEventListener('keydown', onKeyDown);
    addEventListener('keyup', onKeyUp);
    addEventListener('blur', onBlur);
    // Bound to the window and not to our own overlay: the map canvas sits on
    // top of everything we draw except the cards and the HUD, so a pointer
    // over open ground never reaches an element of ours. The handlers filter
    // by target instead, which is also what keeps a tap on a photo from
    // steering.
    addEventListener('pointermove', onPointerMove);
    addEventListener('pointerdown', onPointerDown);
    addEventListener('pointerup', onPointerUp);
    addEventListener('pointercancel', onPointerUp);
    addEventListener('click', onClick);
    addEventListener('contextmenu', onContextMenu);
    addEventListener('wheel', onWheel, { passive: false });
    document.documentElement.addEventListener('mouseleave', onPointerLeave);
    addEventListener('touchstart', onTouchStart, { passive: true });
    addEventListener('touchmove', onTouchMove, { passive: true });
    addEventListener('touchend', onTouchEnd);
    addEventListener('resize', onResize);
    document.addEventListener('fullscreenchange', onFullscreen);
    document.addEventListener('visibilitychange', onVisibility);
  }

  function onResize() {
    if (!on) return;
    fitFrame();
  }

  function onFullscreen() {
    // Leaving full screen with F11 or the browser's own gesture means leaving
    // the mode; staying in a hidden-chrome flight the user just dismissed
    // would be the app arguing with them.
    if (on && !document.fullscreenElement) exit();
  }

  function exit(opts = {}) {
    if (!on) return;
    on = false;
    flying = false;
    cancelAnimationFrame(raf);
    raf = null;
    clearTimeout(introTimer);
    Engine.stop();

    removeEventListener('keydown', onKeyDown);
    removeEventListener('keyup', onKeyUp);
    removeEventListener('blur', onBlur);
    removeEventListener('pointermove', onPointerMove);
    removeEventListener('pointerdown', onPointerDown);
    removeEventListener('pointerup', onPointerUp);
    removeEventListener('pointercancel', onPointerUp);
    removeEventListener('click', onClick);
    removeEventListener('contextmenu', onContextMenu);
    removeEventListener('wheel', onWheel);
    document.documentElement.removeEventListener('mouseleave', onPointerLeave);
    removeEventListener('touchstart', onTouchStart);
    removeEventListener('touchmove', onTouchMove);
    removeEventListener('touchend', onTouchEnd);
    removeEventListener('resize', onResize);
    document.removeEventListener('fullscreenchange', onFullscreen);
    document.removeEventListener('visibilitychange', onVisibility);

    for (const [, node] of cards) node.remove();
    cards.clear();
    for (const [, node] of chips) node.remove();
    chips.clear();
    if (viewer) closeShot();

    // The bike's scene is kept for the next ride; its canvas goes, and the
    // map gets its ceilings back.
    map.off('render', onMapRender);
    if (bk.canvas) bk.canvas.hidden = true;
    if (br.canvas) br.canvas.hidden = true;
    if (hr.canvas) { hr.canvas.hidden = true; hr.canvas.style.opacity = ''; }
    if (fr.canvas) fr.canvas.hidden = true;
    if (elBirds) elBirds.hidden = true;
    if (el3d) el3d.hidden = true;
    swapping = false;
    clearTouch();
    if (restore && restore.maxPitch !== undefined) {
      map.setMaxPitch(restore.maxPitch);
      map.setMaxZoom(restore.maxZoom);
    }

    map.getContainer().style.transform = '';
    worldEl.style.transform = '';
    sky.style.transform = '';
    elThr.style.background = '';
    document.body.classList.remove('flying', 'fly-paused', 'fly-burn', 'fly-unarmed', 'fly-balloon', 'fly-rig3d', 'fly-bare', 'fly-bike', 'fly-f5', 'fly-car', 'fly-super', 'fly-jet', 'fly-jet-hud', 'fly-hawk', 'fly-hawk-zoom', 'fly-falkor');
    if (jt.canvas) jt.canvas.hidden = true;
    if (elGloc) elGloc.style.opacity = 0;
    if (jt.saved) {
      // The map gets its own camera back: clamped to the ground, level, its
      // own sky and its own ceilings.
      map.setCenterClampedToGround(true);
      map.setMaxPitch(jt.saved.maxPitch);
      map.setMaxZoom(jt.saved.maxZoom);
      map.setRoll(0);
      try { map.setSky(jt.saved.sky); } catch (_) { /* the style has none */ }
      jt.saved = null;
    }
    delete document.body.dataset.flyView;
    coneEl.classList.remove('go');
    document.documentElement.style.removeProperty('--fly-ox');
    document.documentElement.style.removeProperty('--fly-oy');

    removeLayers();
    if (restore && restore.hidden) showOverlays(restore.hidden);
    // The satellite's street names wait out a flight (app.js, applyLabels).
    if (typeof applyLabels === 'function') applyLabels();

    map.dragPan.enable();
    map.scrollZoom.enable();
    map.doubleClickZoom.enable();
    map.keyboard.enable();
    map.touchZoomRotate.enable();
    map.dragRotate.enable();

    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});

    const back = restore;
    restore = null;
    setFov(back.fov);
    if (map.setPixelRatio) map.setPixelRatio(undefined);   // back to the device's own
    map.resize();

    // What you flew to is the find, so the position stays; everything else -
    // the base map, the tilt, the zoom - goes back to how it was, because
    // those were choices made before the flight and not by it.
    const land = () => map.easeTo({
      center: [pos.lng, pos.lat],
      roll: 0,
      elevation: 0,
      zoom: Math.max(back.zoom, 15.5),
      bearing: back.bearing,
      pitch: back.pitch,
      duration: 900
    });

    if (back.base !== flyBase) {
      // The style swap rebuilds everything through `applyOverlays`, terrain
      // included. Restoring it here as well would start a round of DEM tile
      // requests that setStyle then aborts a moment later, which MapLibre
      // reports to the console as a bare AbortError with no explanation.
      map.once('style.load', () => setTimeout(land, 60));
      setBasemap(back.base);
    } else {
      // Back on the base the flight was over. The model stands on flat
      // ground (model3d.js); everything else gets its relief back.
      const flat = typeof BASEMAPS !== 'undefined' && BASEMAPS[back.base] && BASEMAPS[back.base].id === '3d';
      if (!flat && map.getSource('dem')) {
        map.setTerrain({ source: 'dem', exaggeration: TERRAIN_X });
      }
      land();
    }

    if (craftNext) { craft = craftNext.craft; if (craftNext.model) bk.model = craftNext.model; craftNext = null; }

    if (opts.keepPlace) return;
  }

  const isOn = () => on;
  const toggle = () => (on ? exit() : enter());

  /** Which aircraft the next take-off uses. Kept across visits; a flight
   *  already in the air keeps the one it took off in. */
  let craftNext = null;      // { craft, model } chosen during a flight, for the next one
  /** Takes any of the picker's ids. From the picker, 'bike' is the first
   *  bike. From a link (`fromLink`) it keeps whichever of the two bikes is
   *  already chosen: that is what the word meant in every link written
   *  before the picker, where the model came separately (?bike=f5) or from
   *  the last ride. */
  function setCraft(id, fromLink = false) {
    const pick = PICKS.find((p) => p.id === id) || PICKS[id === 'falkor' ? 0 : 1];
    let model = pick.model || null;
    if (fromLink && pick.id === 'bike' && BIKES.includes(bk.model)) model = bk.model;
    try {
      localStorage.setItem(KEY_CRAFT, pick.craft);
      if (model) localStorage.setItem(KEY_MODEL, model);
    } catch (_) { /* fine */ }
    if (on) craftNext = { craft: pick.craft, model };
    else { craft = pick.craft; if (model) bk.model = model; }
    return getCraft();
  }
  /** The picker's id of what the next take-off flies. */
  const getCraft = () => (craftNext ? pickOf(craftNext.craft, craftNext.model || bk.model) : pickOf(craft, bk.model));

  /** The flight model's state, for the tests. */
  const debug = () => {
    const p = bk.rig && bk.rig.phys;
    return {
      on, flying, craft, pick: getCraft(), alt, speed, bearing, bank, pitch: map ? map.getPitch() : 0,
      burn, throttle, mach, gee, buffet, sonic, booms, yaw, armed, stickGain, intro: !!(intro && !intro.hidden),
      view, views: viewsNow(), hasTrails,
      cards: [...cards.values()].filter((n) => !n.hidden).length,
      chips: [...chips.values()].filter((n) => !n.hidden).length,
      lit: near.filter((e) => e.line).map((e) => e.g),
      envelope: envelope(alt),
      jet: jt.ac ? {
        x: jt.ac.pos[0], y: jt.ac.pos[1], z: jt.ac.pos[2], tas: jt.ac.tas, cas: jt.ac.cas, vs: jt.ac.vs,
        heading: jt.ac.heading, pitch: jt.ac.pitch, roll: jt.ac.roll, gamma: jt.ac.gamma, track: jt.ac.track,
        aoa: jt.ac.alpha / RAD, beta: jt.ac.beta / RAD, nz: jt.ac.nz, lever: jt.ac.lever, rpm: jt.ac.rpm, abf: jt.ac.abf,
        gear: jt.ac.gear, gearDown: jt.ac.gearDown, sb: jt.ac.sb, grounded: jt.ac.grounded, crashed: jt.ac.crashed,
        crashWhy: jt.ac.crashWhy, ap: jt.ac.ap, fuel: jt.ac.fuel, ff: jt.ac.ff, stickX: jt.ac.stickX, stickY: jt.ac.stickY,
        look: { ...jt.look }, fov: jt.fov, mode: jt.mode, hold: jt.hold, pull: jt.pull, gInt: jt.gInt, maxG: jt.maxG,
        cam: { bearing: jt.cam.bearing, pitch: jt.cam.pitch, roll: jt.cam.roll },
        map: map ? { bearing: map.getBearing(), pitch: map.getPitch(), roll: map.getRoll ? map.getRoll() : 0, fov: getFov() } : null,
        pit: jt.pit ? jt.pit.debug() : null, canvas: !!(jt.canvas && !jt.canvas.hidden), msg: bk.msg
      } : null,
      balloon: { dT: bal.dT, plume: bal.plume, vz: bal.vz, drift: bal.drift, ride: bal.ride,
                 roll: bal.roll, pit: bal.pit, launch: bal.launch,
                 rig: !!(br.rig && br.canvas && !br.canvas.hidden), glance: br.glance, bare, birds,
                 flock: br.rig && br.rig.flock ? br.rig.flock.debug() : null },
      m3d, flyBase, swapping,
      falkor: { v: fk.v, gamma: fk.gamma, vz: fk.v * Math.sin(fk.gamma), boost: fk.boost, camBank: fk.camBank, view: fk.view,
                rig: !!(fr.rig && fr.canvas && !fr.canvas.hidden), body: fr.rig && on && craft === 'falkor' ? fr.rig.debug() : null },
      hawk: { v: hk.v, vz: hk.vz, flap: hk.flap, stoop: hk.stoop, stamina: hk.stamina, perched: hk.perched,
              lift: hk.lift, zoomK: hk.zoomK, fov: hk.fov, lands: hk.lands, pitchTrim,
              caught: hk.caught, missed: hk.missed, carry: hk.carry, camBank: hk.camBank, load: hk.load, stoopLock: hk.stoopLock,
              prey: prey.list.map((q) => ({ id: q.id, lat: q.lat, lng: q.lng, run: q.run > 0, d: q.d, name: q.kind.name })),
              rig: !!(hr.rig && hr.canvas && !hr.canvas.hidden), beats: hr.rig ? hr.rig.state.beats : 0 },
      bike: p ? {
        x: p.pos.x, y: p.pos.y, z: p.pos.z, vx: p.vel.x, vy: p.vel.y, vz: p.vel.z,
        throttle: p.throttle, spoolRear: p.spoolRear, spoolLift: p.spoolLift, collective: p.collective,
        ab: p.ab, vert: p.vert, steer: p.steer, pitchCmd: p.pitch, grounded: p.grounded, crashed: p.crashed,
        model: bk.model, assist: p.assist, heading: bk.rig.heading(), bank: bk.rig.bank(), nose: bk.rig.nose(),
        w: [p.angVel.x, p.angVel.y, p.angVel.z].map((v) => +v.toFixed(2)),
        cam: bk.cam, camRoll: bk.camRoll, want: { ...bk.want }, pose: bk.pose, crashes: bk.crashes,
        visible: bk.rig.bike.group.visible, canvas: !!(bk.canvas && !bk.canvas.hidden),
        cabLook: bk.rig.cabLook ? bk.rig.cabLook() : null,
        mapCam: on && craft === 'bike' ? mapCamera() : null, msg: bk.msg,
        wind: { x: p.wind.W.x, z: p.wind.W.z, speed: p.wind.speed }
      } : null
    };
  };

  /** For the address bar (syncView in app.js): the view the flight is in, and
   *  the base map it will land back on - the flight itself is always over the
   *  satellite, and a link should say what the sender had chosen. */
  const getView = () => view;
  const returnBase = () => (restore ? restore.base : null);
  /** Where the aircraft is, not where the camera is: the camera rides behind
   *  and above it, a kilometre off at speed, and a link written from the
   *  camera would start every flight it is opened in that much further on.
   *  Zoom and tilt are the ones the flight will land back to. */
  const place = () => (on && pos ? {
    lat: pos.lat, lng: pos.lng, bearing,
    zoom: restore ? restore.zoom : map.getZoom(),
    pitch: restore ? restore.pitch : map.getPitch()
  } : null);

  return { enter, exit, toggle, isOn, setCraft, getCraft, PICKS, setView, cycleView,
    getView, returnBase, place, debug, balloonRig: () => br.rig, carRig: () => bk.rigs.car || null,
    hawkRig: () => hr.rig, falkorRig: () => fr.rig, toggle3d, toggleBirds,
    /** For the tests: put the hawk at a height, and find rising air. */
    hawkSet: (o) => {
      if (o.alt !== undefined) alt = o.alt;
      if (o.lat !== undefined) pos = { lat: o.lat, lng: o.lng };
      if (o.bearing !== undefined) bearing = o.bearing;
      Object.assign(hk, o.hk || {});
      Object.assign(fk, o.fk || {});
    },
    thermalAt: (lat, lng, h) => thermal(lat, lng, h),
    /** The F-16's flight, for the tests: to stand it on the ground or put it on short finals. */
    jetAc: () => jt.ac };
})();
