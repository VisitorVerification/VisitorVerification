const faceCard = document.getElementById("face-id");
const faceTitle = document.getElementById("face-id-title");
const faceDetail = document.getElementById("face-id-detail");
const turnGuide = document.getElementById("face-id-turn");
const turnStep = document.getElementById("face-id-step");
const turnProgress = document.getElementById("face-id-progress");
const faceCopy = {
  waiting: ["카메라 연결을 기다리고 있어요", "영상이 준비되면 얼굴을 확인할 수 있어요."],
  offline: ["카메라에 연결할 수 없어요", "카메라 연결을 확인하거나 직원에게 문의해 주세요."],
  idle: ["카메라를 바라봐 주세요", "얼굴이 화면에 보이면 자동으로 확인을 시작해요."],
  scanning: ["얼굴을 확인하고 있어요", "잠시 카메라를 바라봐 주세요."],
  success: ["얼굴 확인이 완료됐어요", "안내에 따라 입장해 주세요."],
  error: ["카운터에서 확인해 주세요", "직원이 방문 확인을 도와드릴게요."],
};

function renderFaceStatus({ state, kind = "", message, detail, turn }) {
  const [title, description] = faceCopy[state];
  if (faceCard.dataset.state !== state) faceCard.dataset.state = state;
  if (faceCard.dataset.kind !== kind) faceCard.dataset.kind = kind;
  const nextTitle = message || title;
  const nextDetail = detail ?? (turn ? "화면의 안내에 맞춰 천천히 고개를 돌려 주세요." : description);
  if (faceTitle.textContent !== nextTitle) faceTitle.textContent = nextTitle;
  if (faceDetail.textContent !== nextDetail) faceDetail.textContent = nextDetail;
  turnGuide.hidden = !turn;
  if (turn) {
    const nextStep = `${turn.step}단계 / ${turn.steps}단계 · ${Math.ceil(turn.remaining)}초`;
    if (turnStep.textContent !== nextStep) turnStep.textContent = nextStep;
    turnProgress.max = turn.total;
    turnProgress.value = turn.remaining;
  }
}

async function refreshFaceStatus() {
  try {
    const response = await fetch(faceCard.dataset.statusUrl, {
      cache: "no-store",
      signal: AbortSignal.timeout(2000),
    });
    if (!response.ok) throw new Error("Face status unavailable");
    renderFaceStatus(await response.json());
  } catch {
    renderFaceStatus({ state: "offline" });
  } finally {
    setTimeout(refreshFaceStatus, 250);
  }
}

refreshFaceStatus();
