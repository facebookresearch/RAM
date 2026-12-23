// The Results section's three tasks each show a small animation right of their "See task setup" toggle, looping while
// it is in view (user 12-12: moved from the subtitle to the "AutoClimb on ... Tasks" headings, 「滚到就播 循环播放吧」,
// then to the toggle under each heading, 「放到see task setup的右边更合适」). Our robot stands at the left of each scene
// and turns to the reader and hops when it is done: Coding a line of code typed and the tests passing, Computer Use a
// window with a photo whose Send button gets clicked, Auto Post-Training a GPU with spinning fans onto which the robot
// throws three small robots, each with its own progress bar. A scene stands on the toggle text's ink bottom and reaches
// up into the room between the toggle and the heading above, stopping a little under the heading (「底部可以对齐see task
// setup的底部 但是顶部可以稍微高点」); it starts one word space after the toggle's text. Without JS, on narrow screens
// and with reduced motion the toggles stay plain.
(function () {
  "use strict";
  var HEADINGS = {"autoclimb-on-swe-tasks": "coding", "autoclimb-on-computer-use-tasks": "cua",
                  "autoclimb-on-auto-post-training-tasks": "ptb"};
  var mq = window.matchMedia ? function (q) { return window.matchMedia(q).matches; } : function () { return false; };
  if (mq("(prefers-reduced-motion: reduce)")) return;

  var SPRITE = "task_robot.png";
  var SHEET = {"frame_w":86,"frame_h":127,"n_frames":15,"stand":8,"front":11,"turn":[12,13],"stand_x":[7,79],"front_head":21,"front_foot":118,"stand_top":9,"hop_rows":11};                                       // the sheet's layout, filled in by build_js.py (else fetched)
  var HOLD = 1.5;                                         // seconds a finished scene stays before it plays again
  var KID = 0.36;                                         // the thrown robots' size, relative to the thrower
  var CARD = 0.45, BAR_H = 0.1, BAR_GAP = 0.04;           // the GPU card, the bars and their gap, in robot heights
  var FILL = [0.7, 1.0, 0.85];                            // seconds each thrown robot's progress bar takes
  var TURN_DT = 0.06;                                     // seconds per frame while the robot turns
  var GPU_W = 42, GPU_H = 15, CARD_TOP = 0.6, FAN_X = [9.0, 21.7, 34.4], FAN_Y = 6.8;   // the GPU's viewBox units
  function pt(cx, cy, r, th) { return (cx + r * Math.sin(th)).toFixed(2) + " " + (cy - r * Math.cos(th)).toFixed(2); }
  function fan(cx, cy) {                                  // a fan well: five swept blades (the part that spins), a hub
    var blades = "";
    for (var k = 0; k < 5; k++) {
      var a0 = 2 * Math.PI * k / 5, lead = [], trail = [];
      for (var i = 0; i <= 6; i++) {
        var t = i / 6, r = 1.2 + 3.3 * t;
        var th = a0 + (-10 + 36 * Math.pow(t, 1.3)) * Math.PI / 180, w = (44 - 10 * t) * Math.PI / 180;
        lead.push(pt(cx, cy, r, th));
        trail.unshift(pt(cx, cy, r, th - w));
      }
      blades += '<path d="M' + lead.concat(trail).join(" L") + 'Z" fill="#C3CAD3"/>';
    }
    return '<circle cx="' + cx + '" cy="' + cy + '" r="5.2" fill="#262B35" stroke="#566072" stroke-width="0.6"/>' +
      '<g class="acw-fan"><circle cx="' + cx + '" cy="' + cy + '" r="4.7" fill="none"/>' + blades + "</g>" +
      '<circle cx="' + cx + '" cy="' + cy + '" r="1.4" fill="#8F98A6"/>';
  }
  // the coding scene (user 「coding和cua太像了 coding那边应该有简单的typing在code snippet吧」, 「coding也没有个结束
  // 动作」, then back to two rows once the box got taller, 「现在这个放大了 …可以做成之前的2行的那个动画了吧」): a line
  // of code typed with a caret, then `pytest` in the terminal below, and the tests pass: a green "passed" and the
  // terminal's top edge turning green
  var MONO = "SFMono-Regular,Consolas,Liberation Mono,Menlo,monospace";
  var KW = "#C678DD", TX = "#ABB2BF", OP = "#56B6C2";
  var CODE = [["return ", KW], ["a", TX], [" + ", OP], ["b", TX]];
  var CODE_W = 80, CODE_H = 30;    // the scene's viewBox; wide enough for the code at ~8 px with the box ~29 px tall
  function codingSvg() {
    return '<svg viewBox="0 0 ' + CODE_W + " " + CODE_H + '" class="acw-svg acw-coding">' +
      '<rect x="1" y="1" width="' + (CODE_W - 2) + '" height="28" rx="3.5" fill="#282C34"/>' +
      '<text class="acw-new" x="6.8" y="12.2" text-anchor="end" font-family="' + MONO + '" font-size="6" ' +
      'fill="#4B5263">2</text>' +                                                                     // its line number
      '<rect class="acw-new" x="8" y="4.9" width="1" height="8.4" fill="#98C379"/>' +               // the added-line marker
      '<text class="acw-typed" x="10.5" y="12.2" font-family="' + MONO + '" font-size="8.5">' +
      CODE.map(function (t) { return '<tspan fill="' + t[1] + '"></tspan>'; }).join("") +
      '<tspan class="acw-caret" fill="#528BFF">|</tspan></text>' +
      '<path d="M1 17 H' + (CODE_W - 1) + ' V25.5 A3.5 3.5 0 0 1 ' + (CODE_W - 4.5) + ' 29 H4.5 A3.5 3.5 0 0 1 1 25.5 Z" ' +
      'fill="#1E2127"/>' +                                                                            // the terminal
      '<rect class="acw-runbar" x="1" y="17" width="' + (CODE_W - 2) + '" height="0.9" fill="#3A3F4B"/>' +
      '<text class="acw-cmd" x="4" y="25" font-family="' + MONO + '" font-size="6.6"><tspan fill="#5C6370">$ </tspan>' +
      '<tspan fill="' + TX + '"></tspan></text>' +
      '<text class="acw-pass" x="' + (CODE_W - 4) + '" y="25" text-anchor="end" font-family="' + MONO + '" ' +
      'font-size="6.6" font-weight="bold" fill="#98C379">\u2713 passed</text></svg>';
  }
  var CUA_W = 52, CUA_H = 22;                             // the Computer Use window's viewBox
  var MINI_SVG = {
    cua:                                                  // a window: a photo, and a Send button the cursor clicks
      '<svg viewBox="0 0 ' + CUA_W + " " + CUA_H + '" class="acw-svg acw-cua">' +
      '<rect x="0.75" y="0.75" width="50.5" height="20.5" rx="3" fill="#F5F7F9" stroke="#C9CFD6" stroke-width="1.5"/>' +
      '<rect x="3.5" y="3.5" width="19" height="15" rx="1.2" fill="#DCEBFA"/>' +            // the photo: sky,
      '<circle cx="18.5" cy="7.3" r="1.9" fill="#F4C542"/>' +                                 // the sun,
      '<path d="M3.7 15.6 L9 10.3 L12.8 14 L15.7 11.8 L22.3 18.2 L22.3 18.5 H3.7 Z" fill="#7DB07A"/>' +   // hills
      '<path d="M3.7 18.5 V17 L7.4 14.8 L11.6 18.5 Z" fill="#5E9A5E"/>' +
      '<rect class="acw-btn" x="26" y="5.5" width="22.5" height="11" rx="2.6"/>' +
      '<text class="acw-btnlabel" x="37.25" y="12.9" text-anchor="middle" font-size="5.6" font-weight="600" ' +
      'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" fill="#57606A">Send</text>' +
      '<path class="acw-btncheck" d="M33.4 11.1 l2.5 2.5 l5.3 -5.4" fill="none" stroke="#fff" stroke-width="2" ' +
      'stroke-linecap="round" stroke-linejoin="round"/>' +
      '<path class="acw-cursor" d="M0 0 L0 9.5 L2.7 7 L4.6 11.2 L6.3 10.4 L4.5 6.3 L8 6.3 Z" fill="#24292F" ' +
      'stroke="#fff" stroke-width="0.8" stroke-linejoin="round"/></svg>',
    gpu:                                                  // a three-fan card seen from the fan side, on its gold fingers
      '<svg viewBox="0 0 ' + GPU_W + " " + GPU_H + '" class="acw-svg">' +
      '<rect x="0.3" y="0.3" width="2.2" height="14.4" rx="0.7" fill="#C9CFD6"/>' +
      '<rect x="11" y="12.4" width="20" height="2.4" rx="0.4" fill="#E3B95A"/>' +
      '<rect x="2" y="' + CARD_TOP + '" width="39.6" height="12.4" rx="2.2" fill="#3B4150"/>' +
      FAN_X.map(function (x) { return fan(x, FAN_Y); }).join("") + "</svg>"
  };


  var meta = null;                                        // the sprite sheet's layout, shared by the three scenes
  function px(v) { return v.toFixed(2) + "px"; }
  function el(cls, parent) {
    var e = document.createElement("span");
    e.className = cls;
    parent.appendChild(e);
    return e;
  }
  function ease(u) { return u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2; }
  function sprite(e, s, f) {                              // e shows sheet frame f at scale s
    var fw = meta.frame_w * s, fh = meta.frame_h * s;
    e.style.width = px(fw);
    e.style.height = px(fh);
    e.style.backgroundImage = "url(" + SPRITE + ")";
    e.style.backgroundSize = px(meta.n_frames * fw) + " " + px(fh);
    e.style.backgroundPosition = px(-f * fw) + " 0px";
  }
  function q(e, sel) { return e.querySelectorAll ? Array.prototype.slice.call(e.querySelectorAll(sel)) : []; }

  function Scene(hd, h, kind) {                           // the scene right of h (the toggle under heading hd), its loop
    var text = null, base, mini, run = 0, visible = false;
    var EM = 16, GROUND = 0, BAND = 0, SCENE_H = 0, A = 0, S = 1, HOP = 0, ROOM = 0;
    var agent = null, kids = [], bars = [], fans = [], kidX = [], handX = 0, cardTop = 0;
    for (var c = h.firstChild; c; c = c.nextSibling) if (c.nodeType === 3 && c.data.trim()) { text = c; break; }
    if (!text) return null;
    base = document.createElement("span");                // a zero-size inline-block on the toggle text's baseline
    base.className = "acw-base";
    h.insertBefore(base, h.firstChild);
    mini = el("acw-mini", h);
    mini.setAttribute("aria-hidden", "true");
    h.classList.add("acw-host");

    function tween(id, dur, fn, easing) {
      return new Promise(function (resolve, reject) {
        var t0 = null;
        function step(ts) {
          if (id !== run) { reject("stale"); return; }
          if (t0 === null) t0 = ts;
          var u = dur > 0 ? Math.min(1, (ts - t0) / (dur * 1000)) : 1;
          fn(easing ? easing(u) : u);
          if (u < 1) requestAnimationFrame(step); else resolve();
        }
        requestAnimationFrame(step);
      });
    }
    function wait(id, s) {
      return new Promise(function (resolve, reject) {
        setTimeout(function () { if (id !== run) reject("stale"); else resolve(); }, s * 1000);
      });
    }
    function measure() {
      var hr = h.getBoundingClientRect();
      // a font's ink for a text: the top of its tallest letters (asc above the baseline), the bottom of g, p (desc below)
      var ctx = document.createElement("canvas").getContext("2d");
      function ink(e, str) {
        var cs = getComputedStyle(e), em = parseFloat(cs.fontSize) || 16;
        ctx.font = cs.fontStyle + " " + cs.fontWeight + " " + cs.fontSize + " " + cs.fontFamily;
        var tm = ctx.measureText(str);
        return [tm.actualBoundingBoxAscent > 0 ? tm.actualBoundingBoxAscent : 0.72 * em,
                tm.actualBoundingBoxDescent > 0 ? tm.actualBoundingBoxDescent : 0.21 * em, em];
      }
      var hk = ink(hd, hd.textContent.trim()), tk = ink(h, text.data);
      EM = tk[2];
      BAND = hk[0] + hk[1];                               // the heading's letters (the smallest box)
      GROUND = base.offsetTop + tk[1];                    // the toggle text's ink bottom
      // the scene box: from that ink bottom up to 0.4 em under the heading above. The robot is as tall (head top to
      // feet, facing us; A is its height), and the Auto Post-Training scene fits it too: the card is CARD A, the small
      // robots stand on it, their bars just above them
      var ceil = hd.getBoundingClientRect().bottom - hr.top + 0.4 * EM;
      SCENE_H = Math.max(BAND, GROUND - ceil);
      mini.style.height = px(SCENE_H);
      mini.style.top = px(GROUND - SCENE_H);
      A = SCENE_H;
      if (meta) {
        S = A / (meta.front_foot - meta.front_head);
        HOP = meta.hop_rows * S;
      }
      // one word space after the toggle's text (ctx still holds its font)
      var r = document.createRange();
      r.selectNodeContents(text);
      var space = ctx.measureText(" ").width;
      var left = r.getBoundingClientRect().right - hr.left + (space > 0 ? space : 0.28 * EM);
      mini.style.left = px(left);
      ROOM = h.clientWidth - left;
    }

    function addAgent() {                                 // our robot at the scene's left, facing what it works on, its
      if (!meta) return 0;                                // feet on the ground; returns where the rest of the scene starts
      agent = el("acw-agent", mini);
      sprite(agent, S, meta.stand);
      agent.style.left = px(-meta.stand_x[0] * S);
      agent.style.top = px(SCENE_H - meta.front_foot * S);
      var ax = (meta.stand_x[1] - meta.stand_x[0]) * S;
      handX = 0.7 * ax;
      return ax + 0.12 * A;
    }
    function buildPtb() {                                 // the thrower, the GPU, three robots to throw and their bars
      var robots = !!meta, gx = addAgent();
      var hc = CARD * A, u = hc / GPU_H, gw = GPU_W * u;
      var g = el("acw-gpu", mini);
      g.innerHTML = MINI_SVG.gpu;
      g.style.left = px(gx);
      g.style.width = px(gw);
      g.style.height = px(hc);
      fans = q(g, ".acw-fan");
      cardTop = hc - CARD_TOP * u;                        // the card's top edge, above the ground
      var sk = S * KID, tip = robots ? cardTop + (meta.front_foot - meta.stand_top) * sk : cardTop;
      var bw = 0.8 * (FAN_X[1] - FAN_X[0]) * u, bh = BAR_H * A;
      for (var i = 0; i < 3; i++) {
        var cx = gx + FAN_X[i] * u;
        if (robots) {                                     // a small robot standing on the card above fan i
          var k = el("acw-kid", mini);
          sprite(k, sk, meta.stand);
          k.style.left = px(cx - (meta.stand_x[0] + meta.stand_x[1]) / 2 * sk);
          k.style.top = px(SCENE_H - cardTop - meta.front_foot * sk);
          kids.push(k);
        }
        var b = el("acw-bar", mini);                      // its progress bar, above its sprout
        el("acw-fill", b);
        b.style.left = px(cx - bw / 2);
        b.style.width = px(bw);
        b.style.height = px(bh);
        b.style.borderRadius = px(bh / 2);
        b.style.top = px(SCENE_H - tip - BAR_GAP * A - bh);
        bars.push(b);
        kidX.push(cx);
      }
      return gx + gw;
    }
    function build() {                                    // a fresh scene, hidden; returns its width
      mini.className = "acw-mini acw-" + kind;
      mini.innerHTML = "";
      agent = null;
      kids = [];
      bars = [];
      fans = [];
      kidX = [];
      var w;
      if (kind === "ptb") {
        w = buildPtb();
      } else {                                            // the robot, then the screen it works on
        var sx = addAgent(), sw = SCENE_H * (kind === "coding" ? CODE_W / CODE_H : CUA_W / CUA_H);
        var c = el("acw-screen", mini);
        c.innerHTML = kind === "coding" ? codingSvg() : MINI_SVG[kind];
        c.style.left = px(sx);
        c.style.width = px(sw);
        c.style.height = px(SCENE_H);
        w = sx + sw;
      }
      mini.style.width = px(w);
      return w;
    }
    function agentY(y) { if (agent) agent.style.transform = y ? "translateY(" + px(y) + ")" : ""; }
    async function typeInto(id, parts, toks, dt) {        // toks' texts into parts, key by key
      for (var j = 0; j < toks.length && j < parts.length; j++) {
        for (var n = 1; n <= toks[j][0].length; n++) {
          parts[j].textContent = toks[j][0].slice(0, n);
          await wait(id, dt * (0.75 + 0.5 * Math.random()));
        }
      }
    }
    async function typeCode(id) {                         // the line typed, then `pytest`, then the tests pass
      var line = q(mini, ".acw-typed")[0], cmd = q(mini, ".acw-cmd")[0], caret = q(mini, ".acw-caret")[0];
      await wait(id, 0.35);
      q(mini, ".acw-new").forEach(function (e) { e.style.visibility = "visible"; });   // its line number and marker
      if (line) await typeInto(id, q(line, "tspan:not(.acw-caret)"), CODE, 0.07);
      await wait(id, 0.25);
      if (cmd) {
        if (caret) cmd.appendChild(caret);
        await typeInto(id, q(cmd, "tspan:not(.acw-caret)").slice(1), [["pytest", ""]], 0.05);
        if (caret) caret.classList.add("acw-blink");
        await wait(id, 0.5);                              // the tests run
        if (caret) caret.style.visibility = "hidden";
      }
      mini.classList.add("acw-passed");                   // and pass
    }
    async function ptb(id) {
      fans.forEach(function (f) { f.classList.add("acw-go"); });   // the GPU runs
      var handY = 0.45 * A, arc = 0.5 * A;
      await Promise.all([2, 1, 0].map(function (i, j) {   // the farthest first
        var k = kids[i], dx0 = handX - kidX[i], dy0 = cardTop - handY, bobbed = false;
        return wait(id, 0.15 + 0.18 * j).then(function () {
          if (!k) return null;
          return tween(id, 0.4, function (u) {            // thrown in an arc from the thrower's hand onto fan i
            k.style.opacity = String(Math.min(1, u * 4));
            k.style.transform = "translate(" + px(dx0 * (1 - u)) + "," + px(dy0 * (1 - u) - arc * 4 * u * (1 - u)) +
              ") scale(" + (0.35 + 0.65 * u).toFixed(3) + ")";
            if (u < 0.25) agentY(-0.5 * HOP * Math.sin(Math.PI * u / 0.25));   // the throw
            else if (!bobbed) { bobbed = true; agentY(0); }
          });
        }).then(function () {                             // its bar appears and fills
          bars[i].classList.add("acw-show");
          var fill = bars[i].firstChild;
          return tween(id, FILL[i], function (u) { fill.style.width = (100 * u).toFixed(1) + "%"; }, ease);
        }).then(function () {                             // done: the bar deepens and the robot hops
          bars[i].classList.add("acw-done");
          if (!k) return null;
          return tween(id, 0.22, function (u) { k.style.transform = "translateY(" + px(-0.1 * A * 4 * u * (1 - u)) + ")"; });
        });
      }));
    }
    async function cheer(id) {                            // done: the robot turns to the reader and hops
      if (!agent) return;
      var turn = meta.turn.slice().reverse().concat([meta.front]);
      for (var t = 0; t < turn.length; t++) {
        sprite(agent, S, turn[t]);
        await wait(id, TURN_DT);
      }
      await tween(id, 0.32, function (u) { agentY(-HOP * 4 * u * (1 - u)); });
    }

    async function loop() {                               // play, hold, fade, again, while the heading is in view
      var id = ++run;
      try {
        while (visible) {
          measure();
          if (mq("(max-width: 700px)") || build() > ROOM) { mini.classList.remove("acw-on"); return; }
          void mini.offsetWidth;                          // restart the CSS animations
          mini.classList.add("acw-on");
          if (kind === "ptb") await ptb(id);
          else if (kind === "coding") await typeCode(id);
          else await wait(id, 1.4);
          await cheer(id);
          await wait(id, HOLD);
          mini.classList.remove("acw-on");                // fade out, then start over
          await wait(id, 0.4);
        }
      } catch (e) {
        if (e !== "stale") throw e;
      }
    }
    function stop() {
      run++;
      mini.classList.remove("acw-on");
    }
    return {
      show: function () { if (!visible) { visible = true; loop(); } },
      hide: function () { visible = false; stop(); },
      restart: function () { if (visible) { stop(); loop(); } }
    };
  }

  function start() {
    var scenes = [];
    Object.keys(HEADINGS).forEach(function (hid) {
      var hd = document.getElementById(hid), det = hd && hd.nextElementSibling;   // the heading, then its setup toggle
      var h = det && det.tagName === "DETAILS" ? det.querySelector("summary") : null;
      var sc = h && Scene(hd, h, HEADINGS[hid]);
      if (!sc) return;
      scenes.push(sc);
      if ("IntersectionObserver" in window) {
        new IntersectionObserver(function (es) {
          es.forEach(function (e) { if (e.isIntersecting) sc.show(); else sc.hide(); });
        }, {threshold: 0.5}).observe(h);
      } else {
        sc.show();
      }
    });
    var tid = 0;
    window.addEventListener("resize", function () {     // re-measure: the scenes start over
      clearTimeout(tid);
      tid = setTimeout(function () { scenes.forEach(function (sc) { sc.restart(); }); }, 200);
    });
  }

  function inkRows(img, m) {                              // each frame's first and last rows with alpha >= 128
    try {
      var c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = m.frame_h;
      var g = c.getContext("2d");
      g.drawImage(img, 0, 0);
      var a = g.getImageData(0, 0, c.width, c.height).data, out = [];
      for (var f = 0; f < m.n_frames; f++) {
        var top = -1, bottom = -1;
        for (var y = 0; y < m.frame_h; y++) {
          for (var x = f * m.frame_w; x < (f + 1) * m.frame_w; x++) {
            if (a[(y * c.width + x) * 4 + 3] >= 128) { if (top < 0) top = y; bottom = y + 1; break; }
          }
        }
        out.push(top < 0 ? null : [top, bottom]);
      }
      return out;
    } catch (e) {
      return null;
    }
  }
  function loadSprite(done) {                             // the robots' sprite sheet, then done()
    if (SHEET) {                                          // laid out at build time: no fetch, no canvas read
      meta = SHEET;
      new Image().src = SPRITE;
      done();
      return;
    }
    fetch("task_robot.json").then(function (r) { return r.json(); }).then(function (m) {
      if (m.front === undefined) { m.front = m.stand; m.front_nosprout = m.stand_nosprout; m.turn = []; }
      if (!m.stand_x) m.stand_x = m.union_x;
      var img = new Image();
      img.onload = function () {
        m.n_frames = Math.round(img.naturalWidth / m.frame_w);   // the sheet is one row of equal frames
        var ink = inkRows(img, m) || [];
        var head = ink[m.front_nosprout], feet = ink[m.front], stand = ink[m.stand], hop = ink[m.happy];
        m.front_head = head ? head[0] : (m.top_y || 0);
        m.front_foot = feet ? feet[1] : m.foot_y;
        m.stand_top = stand ? stand[0] : (m.top_y || 0);
        m.hop_rows = feet && hop ? Math.max(0, feet[1] - hop[1]) : 0.08 * m.frame_h;   // happy = the cheer's top
        if (m.front_foot > m.front_head) meta = m;
        done();
      };
      img.onerror = done;
      img.src = SPRITE;
    }).catch(done);
  }

  var go = function () { loadSprite(start); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", go); else go();
})();
