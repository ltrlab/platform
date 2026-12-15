// The night sky behind the pages before anyone signs in: small pixel stars over the picture, on a veil that dims it a
// little. They twinkle. Near the pointer they brighten, step aside, and the nearest are joined to it by faint lines; a
// click or a tap on the sky scatters a handful, and now and then a star shoots across. Scrolling stirs them as a thick
// liquid would: the scroll pushes them, they follow late, nearer ones further, and they slow to rest after it ends.
// Where less motion is asked for, they are drawn once and stay still. They take no clicks: the page under them does.
const canvas = document.getElementById('sky');
const pen = canvas && canvas.getContext('2d');
const still = matchMedia('(prefers-reduced-motion: reduce)');
const COLOURS = ['255, 255, 255', '228, 216, 255', '164, 192, 255', '240, 176, 255']; // White, lavender, blue, pink.
const NEAR = 150; // How near the pointer a star notices it, in the page's pixels.
const JOINED = 6; // How many of the nearest stars a line joins to the pointer.
const AWAY = { x: -1e5, y: -1e5 };
let stars = [];
let sparks = [];
let shooting = null;
let width = 0;
let height = 0;
let ratio = 1;
let last = 0;
let nextShooting = 0;
const pointer = { ...AWAY };
// The stir of a scroll. A scroll adds to `push`, which fades; `flow`, how fast the stars move, follows it late. The
// two together are the thick liquid: nothing moves at once, and nothing stops at once.
const STIR = { push: 0, flow: 0, scrolled: window.scrollY };
const PUSH_FADES = 2.6; // How fast a push fades, each second.
const FLOW_FOLLOWS = 4; // How fast the stars take up the push, each second.
const FLOW_MOST = 900; // The fastest they move, in pixels a second.

const pick = (list) => list[Math.floor(Math.random() * list.length)];
const between = (low, high) => low + Math.random() * (high - low);
const snap = (value) => Math.round(value * ratio) / ratio; // On a whole device pixel, so a star stays sharp.

/** Stars for a window this size: fewer on a phone, never more than a few hundred. */
function makeStars() {
  ratio = Math.min(window.devicePixelRatio || 1, 2);
  width = window.innerWidth;
  height = window.innerHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  pen.setTransform(ratio, 0, 0, ratio, 0, 0);
  const count = Math.min(200, Math.round((width * height) / 8000));
  stars = Array.from({ length: count }, () => {
    const big = Math.random() < 0.07;
    return {
      x: Math.random() * width,
      y: Math.random() * height,
      dx: 0, // How far it has stepped aside from where it belongs.
      dy: 0,
      size: big ? 2 : Math.random() < 0.3 ? 2 : 1,
      big,
      glow: 0, // How near the pointer is, eased.
      base: between(0.45, 0.95),
      phase: Math.random() * Math.PI * 2,
      speed: between(0.5, 2.2),
      colour: pick(COLOURS),
      depth: big ? between(0.8, 1) : between(0.25, 0.9), // How near it is: a near star moves further with a scroll.
      sway: between(-0.12, 0.12), // How far aside it drifts as it moves, as a speck in a liquid does.
    };
  });
}

/** One star: a square, and for a big or a bright one, a cross of pixels around it, fainter. One that is moving fast
 *  is drawn longer, the way it is going: `streak` is how much longer, in pixels, up or down. */
function drawStar(x, y, size, colour, alpha, cross, streak = 0) {
  const unit = size * 2;
  x = snap(x - unit / 2);
  y = snap(y - unit / 2);
  pen.fillStyle = `rgba(${colour}, ${alpha})`;
  pen.fillRect(x, streak < 0 ? snap(y + streak) : y, unit, unit + Math.abs(snap(streak)));
  if (!cross) return;
  pen.fillStyle = `rgba(${colour}, ${alpha * 0.45})`;
  pen.fillRect(x - unit, y, unit, unit);
  pen.fillRect(x + unit, y, unit, unit);
  pen.fillRect(x, y - unit, unit, unit);
  pen.fillRect(x, y + unit, unit, unit);
}

/** A handful of stars flung out from where the sky was clicked, and one bright one left there, fading. */
function scatter(x, y) {
  for (let each = 0; each < 16; each += 1) {
    const angle = Math.random() * Math.PI * 2;
    const speed = between(50, 230);
    sparks.push({
      x,
      y,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed,
      life: between(0.6, 1.3),
      age: 0,
      size: pick([1, 1, 2]),
      colour: pick(COLOURS),
    });
  }
  sparks.push({ x, y, vx: 0, vy: 0, life: 0.9, age: 0, size: 3, colour: COLOURS[0], cross: true });
}

function frame(now) {
  const seconds = Math.min(0.05, (now - last) / 1000 || 0);
  last = now;
  const time = now / 1000;
  pen.clearRect(0, 0, width, height);

  // The stir: the push fades, and the flow follows it, late.
  STIR.push *= Math.exp(-PUSH_FADES * seconds);
  STIR.flow += (STIR.push - STIR.flow) * (1 - Math.exp(-FLOW_FOLLOWS * seconds));
  if (Math.abs(STIR.flow) < 0.5 && Math.abs(STIR.push) < 0.5) STIR.flow = STIR.push = 0;

  const near = [];
  for (const star of stars) {
    if (STIR.flow) {
      const moved = STIR.flow * star.depth * seconds;
      star.y += moved;
      star.x += moved * star.sway;
      // Off one edge, it comes back in at the other, so the sky is never emptied.
      if (star.y < -12) star.y += height + 24;
      else if (star.y > height + 12) star.y -= height + 24;
      if (star.x < -12) star.x += width + 24;
      else if (star.x > width + 12) star.x -= width + 24;
    }
    const x = star.x + star.dx;
    const y = star.y + star.dy;
    const distance = Math.hypot(x - pointer.x, y - pointer.y) || 1;
    const close = Math.max(0, 1 - distance / NEAR);
    // It steps aside from the pointer, and back when the pointer goes.
    const push = close * close * 26;
    star.dx += (((x - pointer.x) / distance) * push - star.dx) * 0.08;
    star.dy += (((y - pointer.y) / distance) * push - star.dy) * 0.08;
    star.glow += (close - star.glow) * 0.12;
    const twinkle = 0.5 + 0.5 * Math.sin(time * star.speed + star.phase);
    const alpha = Math.min(1, star.base * (0.5 + 0.5 * twinkle) + star.glow * 0.9);
    const streak = Math.max(-14, Math.min(14, -STIR.flow * star.depth * 0.018)); // Drawn back along its way.
    drawStar(x, y, star.size + (star.glow > 0.35 ? 1 : 0), star.colour, alpha, star.big || star.glow > 0.55, streak);
    if (close > 0.25) near.push({ x, y, close });
  }

  // Faint lines from the pointer to the stars nearest it, as a constellation drawn as it moves.
  near.sort((one, two) => two.close - one.close);
  pen.lineWidth = 1;
  for (const star of near.slice(0, JOINED)) {
    pen.strokeStyle = `rgba(228, 216, 255, ${star.close * 0.4})`;
    pen.beginPath();
    pen.moveTo(pointer.x, pointer.y);
    pen.lineTo(star.x, star.y);
    pen.stroke();
  }

  sparks = sparks.filter((spark) => (spark.age += seconds) < spark.life);
  for (const spark of sparks) {
    spark.x += spark.vx * seconds;
    spark.y += spark.vy * seconds;
    spark.vx *= 0.97;
    spark.vy *= 0.97;
    drawStar(spark.x, spark.y, spark.size, spark.colour, 1 - spark.age / spark.life, spark.cross);
  }

  // Now and then a star shoots across the sky, a line that fades behind it.
  if (!shooting && now > nextShooting) {
    const right = Math.random() < 0.5;
    shooting = {
      x: between(width * 0.15, width * 0.85),
      y: between(-20, height * 0.3),
      vx: right ? 620 : -620,
      vy: 300,
      age: 0,
    };
    nextShooting = now + between(9000, 18000);
  }
  if (shooting) {
    shooting.age += seconds;
    shooting.x += shooting.vx * seconds;
    shooting.y += shooting.vy * seconds;
    const tail = 0.16;
    const trail = pen.createLinearGradient(
      shooting.x,
      shooting.y,
      shooting.x - shooting.vx * tail,
      shooting.y - shooting.vy * tail,
    );
    trail.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
    trail.addColorStop(1, 'rgba(228, 216, 255, 0)');
    pen.strokeStyle = trail;
    pen.lineWidth = 2;
    pen.beginPath();
    pen.moveTo(shooting.x, shooting.y);
    pen.lineTo(shooting.x - shooting.vx * tail, shooting.y - shooting.vy * tail);
    pen.stroke();
    if (shooting.y > height + 40 || shooting.x < -200 || shooting.x > width + 200) shooting = null;
  }
  requestAnimationFrame(frame);
}

/** The stars drawn once, still, for whoever asked for less motion. */
function drawStill() {
  pen.clearRect(0, 0, width, height);
  for (const star of stars) drawStar(star.x, star.y, star.size, star.colour, star.base, star.big);
}

if (pen) {
  makeStars();
  let resizing = 0;
  window.addEventListener('resize', () => {
    clearTimeout(resizing);
    resizing = setTimeout(() => {
      makeStars();
      if (still.matches) drawStill();
    }, 150);
  });
  if (still.matches) drawStill();
  else {
    const follow = (event) => Object.assign(pointer, { x: event.clientX, y: event.clientY });
    window.addEventListener('pointermove', follow, { passive: true });
    document.documentElement.addEventListener('pointerleave', () => Object.assign(pointer, AWAY));
    window.addEventListener('pointerup', (event) => event.pointerType !== 'mouse' && Object.assign(pointer, AWAY)); // A finger lifted is gone.
    window.addEventListener('pointerdown', (event) => {
      follow(event);
      // On the sky only: a click in a form, on a link or a button is for that.
      if (!event.target.closest('.box, a, button, input, label, select, textarea'))
        scatter(event.clientX, event.clientY);
    });
    // A scroll stirs the stars the way the page went, by up to about four fifths of it for the nearest. Where the
    // page cannot scroll that way, as the sign-in page cannot when it fits the window, a turn of the wheel or a drag
    // of a finger stirs them just the same.
    const STIRS = 2.1; // A push for each pixel scrolled; it carries a star depth × STIRS ÷ PUSH_FADES pixels in all.
    const stir = (pixels) => {
      STIR.push = Math.max(-FLOW_MOST, Math.min(FLOW_MOST, STIR.push + pixels * STIRS));
    };
    const room = () => document.documentElement.scrollHeight - window.innerHeight;
    window.addEventListener(
      'scroll',
      () => {
        stir(STIR.scrolled - window.scrollY);
        STIR.scrolled = window.scrollY;
      },
      { passive: true },
    );
    window.addEventListener(
      'wheel',
      (event) => {
        const down = event.deltaY > 0;
        if (down ? window.scrollY < room() - 1 : window.scrollY > 0) return; // The scroll it makes stirs them.
        stir(-event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? window.innerHeight : 1));
      },
      { passive: true },
    );
    let finger = null;
    window.addEventListener('touchstart', (event) => (finger = event.touches[0].clientY), { passive: true });
    window.addEventListener(
      'touchmove',
      (event) => {
        const y = event.touches[0].clientY;
        if (finger !== null && room() <= 1) stir(y - finger);
        finger = y;
      },
      { passive: true },
    );
    window.addEventListener('touchend', () => (finger = null), { passive: true });
    nextShooting = performance.now() + between(3000, 7000);
    requestAnimationFrame(frame);
  }
}
