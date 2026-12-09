(() => {
  const input = document.querySelector('#admin-pin');
  const field = input.closest('.pin-input');
  const toggle = field.querySelector('.pin-toggle');
  const pupil = toggle.querySelector('.pin-pupil');
  const slash = toggle.querySelector('.pin-slash');
  const progress = document.querySelector('.pin-progress');
  const status = document.querySelector('.pin-status');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const active = new Set();
  let frameId = null;
  let lastTime = 0;

  function spring(value, stiffness, damping, render) {
    return { value, target: value, velocity: 0, stiffness, damping, render };
  }

  function animate(now) {
    const dt = Math.min((now - lastTime) / 1000, 1 / 30) / 4;
    lastTime = now;
    for (const motion of active) {
      for (let step = 0; step < 4; step++) {
        const force = (motion.target - motion.value) * motion.stiffness;
        motion.velocity += (force - motion.velocity * motion.damping) * dt;
        motion.value += motion.velocity * dt;
      }
      if (reducedMotion.matches || (Math.abs(motion.target - motion.value) < .001 && Math.abs(motion.velocity) < .01)) {
        motion.value = motion.target;
        motion.velocity = 0;
        active.delete(motion);
      }
      motion.render(Math.min(1, Math.max(0, motion.value)));
    }
    frameId = active.size ? requestAnimationFrame(animate) : null;
  }

  function move(motion, target) {
    motion.target = target;
    if (reducedMotion.matches) {
      active.delete(motion);
      motion.value = target;
      motion.velocity = 0;
      motion.render(target);
      return;
    }
    active.add(motion);
    if (frameId === null) {
      lastTime = performance.now();
      frameId = requestAnimationFrame(animate);
    }
  }

  // DesignBookmark's soft spring for the bars and its 300/24 eye and label spring.
  const bars = Array.from(progress.children, (bar) => ({
    motion: spring(0, 260, 24, (fill) => bar.style.setProperty('--fill', fill)),
    timer: null,
  }));
  const eye = spring(0, 300, 24, (visibility) => {
    slash.style.strokeDashoffset = visibility;
    pupil.style.transform = `scale(${.5 + .5 * visibility})`;
  });
  const caption = spring(1, 300, 24, (visibility) => {
    status.style.opacity = visibility;
    status.style.transform = `translateY(${(1 - visibility) * 6}px)`;
  });

  function updateProgress() {
    const numeric = /^[0-9]*$/.test(input.value);
    const filled = numeric ? Math.min(input.value.length, bars.length) : 0;
    bars.forEach((bar, index) => {
      const target = index < filled ? 1 : 0;
      clearTimeout(bar.timer);
      if (target === bar.motion.target) return;
      if (index === 0 || reducedMotion.matches) {
        move(bar.motion, target);
      } else {
        bar.timer = setTimeout(() => move(bar.motion, target), index * 60);
      }
    });

    let message = '';
    if (!numeric) message = '숫자만 입력해 주세요';
    else if (filled === bars.length) message = '입력 완료';
    else if (filled) message = '입력 중';
    if (message !== status.textContent) {
      status.textContent = message;
      caption.value = 0;
      caption.velocity = 0;
      move(caption, 1);
    }
  }

  function showPin(visible) {
    input.type = visible ? 'text' : 'password';
    toggle.setAttribute('aria-pressed', String(visible));
    move(eye, Number(visible));
  }

  toggle.addEventListener('click', () => showPin(input.type === 'password'));
  input.addEventListener('input', updateProgress);
  input.addEventListener('change', updateProgress);
  window.addEventListener('pageshow', () => {
    if (input.type === 'text') showPin(false);
    updateProgress();
  });
  field.dataset.enhanced = '';
  toggle.hidden = false;
  progress.hidden = false;
  updateProgress();
})();
