/**
 * LectureMind AI — Obsidian/ThetaWave Frontend Controller
 */

// ── Application State ─────────────────────────────────────────────────────────
let currentVideoId = null;        // SQLite database row ID
let currentYouTubeId = null;      // 11-char YouTube ID
let currentVideoTitle = null;
let youtubePlayer = null;
let isPlayerReady = false;
let allTranscriptSegments = [];   // Cached transcript segments for live search
let activeTab = "chat";

// Phase 2 state
let currentNotesMode = "summary";
let currentNotesContent = null;
let currentQuizNum = 5;
let currentQuizId = null;
let currentQuizQuestions = [];
let userQuizAnswers = {};         // { "1": 2, "2": 0, ... } questionId → selectedIndex


// ── Auth & User State (ThetaWave Style) ───────────────────────────────────────
// Clean up any legacy localStorage tokens from previous test runs so webpage opens cleanly with NO login
if (typeof localStorage !== "undefined" && localStorage.getItem("lecturemind_auth_token")) {
  localStorage.removeItem("lecturemind_auth_token");
}

let currentUser = null;           // { id, email, name, avatar_color, video_count, chat_count }
let authToken = typeof sessionStorage !== "undefined" ? sessionStorage.getItem("lecturemind_auth_token") : null;
let pendingProcessUrl = null;     // Stored URL to auto-process right after login
let authTabMode = "login";        // "login" | "signup"

function getAuthHeaders() {
  const headers = { "Content-Type": "application/json" };
  if (authToken) {
    headers["Authorization"] = `Bearer ${authToken}`;
  }
  return headers;
}


// Suggested prompt starter chips
const DEFAULT_SUGGESTIONS = [
  "Explain the core concept in simple terms",
  "Summarize key formulas and definitions",
  "What examples are given in this video?",
  "Generate 3 practice questions with timestamps",
  "What are the most important exam takeaways?"
];



// ── YouTube Player API ────────────────────────────────────────────────────────
function onYouTubeIframeAPIReady() {
  console.log("[YT API] Ready");
}

function initYouTubePlayer(youtubeVideoId) {
  isPlayerReady = false;

  if (youtubePlayer && typeof youtubePlayer.cueVideoById === "function") {
    try {
      youtubePlayer.cueVideoById(youtubeVideoId);
      isPlayerReady = true;
      return;
    } catch (e) {
      console.warn("Re-creating player:", e);
    }
  }

  try {
    youtubePlayer = new YT.Player("youtube-player", {
      videoId: youtubeVideoId,
      playerVars: {
        autoplay: 0,
        modestbranding: 1,
        rel: 0,
        origin: window.location.origin,
      },
      events: {
        onReady: (event) => {
          isPlayerReady = true;
          try {
            if (event.target && typeof event.target.pauseVideo === "function") {
              event.target.pauseVideo();
            }
          } catch (e) {}
          console.log("[YT Player] Ready (paused, awaiting user playback)");
        },
        onError: (e) => console.warn("[YT Player] Error:", e.data)
      }
    });
  } catch (err) {
    console.error("Failed to initialize YT Player:", err);
  }
}


let cachedRawTranscriptText = "";
let transcriptSyncInterval = null;
let lastActiveSegmentIdx = -1;

function startTranscriptSync() {
  if (transcriptSyncInterval) clearInterval(transcriptSyncInterval);
  transcriptSyncInterval = setInterval(() => {
    if (!youtubePlayer || !isPlayerReady || typeof youtubePlayer.getCurrentTime !== "function") return;
    if (typeof YT !== "undefined" && typeof youtubePlayer.getPlayerState === "function" && youtubePlayer.getPlayerState() !== YT.PlayerState.PLAYING) return;
    if (!allTranscriptSegments || allTranscriptSegments.length === 0) return;
    const t = youtubePlayer.getCurrentTime();
    let matchIdx = -1;
    for (let i = 0; i < allTranscriptSegments.length; i++) {
      if (t >= allTranscriptSegments[i].start_time && (i === allTranscriptSegments.length - 1 || t < allTranscriptSegments[i + 1].start_time)) {
        matchIdx = i;
        break;
      }
    }
    if (matchIdx !== -1 && matchIdx !== lastActiveSegmentIdx) {
      lastActiveSegmentIdx = matchIdx;
      const rows = document.querySelectorAll("#transcript-segments-container .transcript-segment-row");
      rows.forEach((r, idx) => r.classList.toggle("active", idx === matchIdx));
    }
  }, 800);
}

function seekTo(seconds) {
  const sec = parseFloat(seconds);
  if (youtubePlayer && isPlayerReady && typeof youtubePlayer.seekTo === "function") {
    youtubePlayer.seekTo(sec, true);
    youtubePlayer.playVideo();
    startTranscriptSync();
    showToast(`Jumped to ${formatTime(sec)}`, "info");
  } else {
    window.open(`https://www.youtube.com/watch?v=${currentYouTubeId}&t=${Math.floor(sec)}s`, "_blank");
  }
}

function seekRelative(offset) {
  if (youtubePlayer && isPlayerReady && typeof youtubePlayer.getCurrentTime === "function") {
    const current = youtubePlayer.getCurrentTime();
    seekTo(Math.max(0, current + offset));
  }
}


// ── Auth Manager (ThetaWave Style) ────────────────────────────────────────────

async function initAuthSession() {
  if (authToken) {
    try {
      const res = await fetch("/api/auth/me", { headers: getAuthHeaders() });
      if (res.ok) {
        currentUser = await res.json();
        renderUserWidget(currentUser);
      } else {
        // Token invalid / expired
        authToken = null;
        currentUser = null;
        if (typeof sessionStorage !== "undefined") sessionStorage.removeItem("lecturemind_auth_token");
        if (typeof localStorage !== "undefined") localStorage.removeItem("lecturemind_auth_token");
        renderUserWidget(null);

      }
    } catch (e) {
      console.warn("[Auth] Failed to verify token:", e);
      renderUserWidget(null);
    }
  } else {
    renderUserWidget(null);
  }
  loadLibrary();
}

function renderUserWidget(user) {
  const loggedOutBox = document.getElementById("user-widget-logged-out");
  const loggedInBox = document.getElementById("user-widget-logged-in");

  if (!loggedOutBox || !loggedInBox) return;

  if (user) {
    hideElement(loggedOutBox);
    showElement(loggedInBox);

    // Compute initials from name (e.g. "Aditya Mali" -> "AM")
    const names = (user.name || "User").trim().split(/\s+/).filter(Boolean);
    const initials = names.length > 1
      ? (names[0][0] + names[names.length - 1][0]).toUpperCase()
      : (names[0] || "U").slice(0, 2).toUpperCase();

    const avatarEl = document.getElementById("sidebar-user-avatar");
    if (avatarEl) {
      avatarEl.textContent = initials;
      avatarEl.style.background = "";
    }

    const nameEl = document.getElementById("sidebar-user-name");
    if (nameEl) nameEl.textContent = user.name;

    const emailEl = document.getElementById("sidebar-user-email");
    if (emailEl) emailEl.textContent = user.email;

    const dropNameEl = document.getElementById("dropdown-user-name");
    if (dropNameEl) dropNameEl.textContent = user.name;

    const dropEmailEl = document.getElementById("dropdown-user-email");
    if (dropEmailEl) dropEmailEl.textContent = user.email;

    const dropStatsEl = document.getElementById("dropdown-stats");
    if (dropStatsEl) {
      dropStatsEl.textContent = `${user.video_count || 0} lectures saved`;
    }
  } else {
    showElement(loggedOutBox);
    hideElement(loggedInBox);
    closeUserDropdown();
  }
}

function openAuthModal(mode = "login", customSubtitle = null) {
  authTabMode = mode;
  switchAuthTab(mode);

  const subEl = document.getElementById("auth-modal-subtitle");
  if (subEl) {
    subEl.textContent = customSubtitle || "Save your study history, personalized notes, and interactive timestamped Q&A.";
  }

  const errBanner = document.getElementById("auth-error-banner");
  if (errBanner) hideElement(errBanner);

  // Clear password
  const passInput = document.getElementById("auth-password-input");
  if (passInput) passInput.value = "";

  showElement(document.getElementById("auth-modal"));
}

function closeAuthModal() {
  hideElement(document.getElementById("auth-modal"));
}

function switchAuthTab(mode) {
  authTabMode = mode;
  const loginTab = document.getElementById("auth-tab-login");
  const signupTab = document.getElementById("auth-tab-signup");
  const nameField = document.getElementById("auth-name-field");
  const submitText = document.getElementById("auth-submit-text");
  const modalTitle = document.getElementById("auth-modal-title");

  if (mode === "signup") {
    if (loginTab) loginTab.classList.remove("active");
    if (signupTab) signupTab.classList.add("active");
    if (nameField) nameField.style.display = "block";
    if (submitText) submitText.textContent = "Create Account";
    if (modalTitle) modalTitle.textContent = "Create Your Account";
  } else {
    if (loginTab) loginTab.classList.add("active");
    if (signupTab) signupTab.classList.remove("active");
    if (nameField) nameField.style.display = "none";
    if (submitText) submitText.textContent = "Sign In";
    if (modalTitle) modalTitle.textContent = "Sign In to LectureMind";
  }
}

async function handleAuthSubmit(event) {
  event.preventDefault();
  const errBanner = document.getElementById("auth-error-banner");
  const submitBtn = document.getElementById("auth-submit-btn");

  const email = document.getElementById("auth-email-input").value.trim();
  const password = document.getElementById("auth-password-input").value;
  const name = document.getElementById("auth-name-input") ? document.getElementById("auth-name-input").value.trim() : "";

  if (authTabMode === "signup" && !name) {
    showBannerError("auth-error-banner", "Please enter your full name.");
    return;
  }

  if (submitBtn) submitBtn.disabled = true;
  hideElement(errBanner);

  try {
    const endpoint = authTabMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
    const body = authTabMode === "signup"
      ? { email, password, name }
      : { email, password };

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      throw new Error(await parseErrorDetail(res, "Authentication failed."));
    }
    const data = await res.json();

    // Success
    authToken = data.token;
    currentUser = data.user;
    if (typeof sessionStorage !== "undefined") {
      sessionStorage.setItem("lecturemind_auth_token", authToken);
    }

    renderUserWidget(currentUser);
    closeAuthModal();
    loadLibrary();
    showToast(data.message || "Signed in successfully!", "info");

    // If user clicked "Analyze Lecture" before logging in, proceed automatically now!
    if (pendingProcessUrl) {
      const urlToRun = pendingProcessUrl;
      pendingProcessUrl = null;
      document.getElementById("youtube-url-input").value = urlToRun;
      executeVideoProcessing(urlToRun, "hero-process-btn", "onboarding-loader", "onboarding-error");
    }

  } catch (err) {
    showBannerError("auth-error-banner", err.message);
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

async function handleGuestLogin() {
  const errBanner = document.getElementById("auth-error-banner");
  hideElement(errBanner);

  try {
    const res = await fetch("/api/auth/guest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });

    if (!res.ok) throw new Error(await parseErrorDetail(res, "Guest sign in failed."));
    const data = await res.json();

    authToken = data.token;
    currentUser = data.user;
    if (typeof sessionStorage !== "undefined") {
      sessionStorage.setItem("lecturemind_auth_token", authToken);
    }

    renderUserWidget(currentUser);
    closeAuthModal();
    loadLibrary();
    showToast("Signed in as Demo Student!", "info");

    if (pendingProcessUrl) {
      const urlToRun = pendingProcessUrl;
      pendingProcessUrl = null;
      document.getElementById("youtube-url-input").value = urlToRun;
      executeVideoProcessing(urlToRun, "hero-process-btn", "onboarding-loader", "onboarding-error");
    }
  } catch (err) {
    showBannerError("auth-error-banner", err.message);
  }
}

function handleLogout() {
  authToken = null;
  currentUser = null;
  if (typeof sessionStorage !== "undefined") {
    sessionStorage.removeItem("lecturemind_auth_token");
  }
  if (typeof localStorage !== "undefined") {
    localStorage.removeItem("lecturemind_auth_token");
    localStorage.removeItem("lecturemind_active_video_id");
  }

  resetActiveWorkspaceState();
  closeUserDropdown();
  renderUserWidget(null);
  loadLibrary();
  goToMainPage();
  showToast("Logged out successfully.", "info");
}


function toggleUserDropdown(event) {
  if (event) event.stopPropagation();
  const dropdown = document.getElementById("user-dropdown-menu");
  if (dropdown) dropdown.classList.toggle("hidden");
}

function closeUserDropdown() {
  const dropdown = document.getElementById("user-dropdown-menu");
  if (dropdown) dropdown.classList.add("hidden");
}

// Click outside to close user dropdown
document.addEventListener("click", (e) => {
  const section = document.getElementById("sidebar-user-section");
  if (section && !section.contains(e.target)) {
    closeUserDropdown();
  }
});


// ── Video Ingestion & Processing ──────────────────────────────────────────────

async function handleProcessVideo() {
  const input = document.getElementById("youtube-url-input");
  const url = input.value.trim();
  if (!url) {
    showBannerError("onboarding-error", "Please paste a valid YouTube lecture URL.");
    return;
  }

  // Gatekeeper: Prompt login if not authenticated
  if (!currentUser) {
    pendingProcessUrl = url;
    openAuthModal("signup", "Please sign in or create an account to process this lecture and save your study notes.");
    return;
  }

  await executeVideoProcessing(url, "hero-process-btn", "onboarding-loader", "onboarding-error");
}

async function submitModalVideo() {
  const input = document.getElementById("modal-url-input");
  const url = input.value.trim();
  if (!url) {
    showBannerError("modal-error", "Please paste a YouTube URL.");
    return;
  }
  closeNewVideoModal();

  // Gatekeeper: Prompt login if not authenticated
  if (!currentUser) {
    pendingProcessUrl = url;
    openAuthModal("signup", "Please sign in or create an account to process this lecture.");
    return;
  }

  switchMainView("onboarding");
  document.getElementById("youtube-url-input").value = url;
  await handleProcessVideo();
}

function loadPresetUrl(url) {
  document.getElementById("youtube-url-input").value = url;
  if (!currentUser) {
    pendingProcessUrl = url;
    openAuthModal("login", "Sign in to study this preset lecture and save your personal notes.");
    return;
  }
  handleProcessVideo();
}

async function executeVideoProcessing(url, btnId, loaderId, errorId) {
  const btn = document.getElementById(btnId);
  const loader = document.getElementById(loaderId);
  const errorEl = document.getElementById(errorId);

  hideElement(errorEl);
  showElement(loader);
  if (btn) btn.disabled = true;

  try {
    const response = await fetch("/api/videos/process", {
      method: "POST",
      headers: getAuthHeaders(),
      body: JSON.stringify({ youtube_url: url }),
    });

    if (!response.ok) {
      if (response.status === 401) {
        pendingProcessUrl = url;
        openAuthModal("login", "Your session expired. Please sign in again to process lectures.");
        return;
      }
      throw new Error(await parseErrorDetail(response, "Video processing failed."));
    }
    const data = await response.json();

    // Processing Success!
    currentVideoId = String(data.video_id);
    currentYouTubeId = data.youtube_video_id;
    currentVideoTitle = data.title || `Lecture (${currentYouTubeId})`;
    allTranscriptSegments = [];

    localStorage.setItem("lecturemind_active_video_id", String(data.video_id));

    resetQuizToEmptyState();
    const filterInput = document.getElementById("transcript-filter-input");
    if (filterInput) filterInput.value = "";

    updateUIForLoadedVideo(data);
    switchMainTab("chat");
    switchMainView("workspace");
    initYouTubePlayer(currentYouTubeId);
    renderSuggestions(DEFAULT_SUGGESTIONS);
    fetchAndDisplayTranscript(currentVideoId);
    fetchAndDisplayChatHistory(currentVideoId);
    fetchAndDisplaySavedNotes(currentVideoId);
    fetchAndDisplayQuizHistory(currentVideoId);
    startTranscriptSync();

    // Refresh the library and user stats
    await loadLibrary();
    if (currentUser) {
      currentUser.video_count = cachedLibraryVideos.length;
      renderUserWidget(currentUser);
    }

    if (data.from_cache) {
      showToast("Loaded from your library", "info");
    } else {
      showToast(`Indexed ${data.chunk_count} lecture sections`);
    }

  } catch (err) {
    showBannerError(errorId, err.message);
  } finally {
    hideElement(loader);
    if (btn) btn.disabled = false;
  }
}

// ── Cached Library State ──────────────────────────────────────────────────────
let cachedLibraryVideos = [];
let pendingDeleteVideoId = null;
let pendingDeleteVideoTitle = "";

function updateUIForLoadedVideo(data) {
  const title = data.title || "YouTube Lecture";
  const topbarTitle = document.getElementById("topbar-title");
  if (topbarTitle) topbarTitle.textContent = title;
  const lectureTitle = document.getElementById("lecture-title-display");
  if (lectureTitle) lectureTitle.textContent = title;
  const sidebarTitle = document.getElementById("sidebar-video-title");
  if (sidebarTitle) sidebarTitle.textContent = title;
  const sidebarChunks = document.getElementById("sidebar-video-chunks");
  if (sidebarChunks) sidebarChunks.textContent = `${data.chunk_count} sections`;
  const chunkBadge = document.getElementById("chunk-count-badge");
  if (chunkBadge) chunkBadge.textContent = `${data.chunk_count} sections`;

  const activeDeleteBtn = document.getElementById("active-video-delete-btn");
  if (activeDeleteBtn) activeDeleteBtn.classList.remove("hidden");

  const notesTitle = document.getElementById("notes-lecture-title");
  if (notesTitle) notesTitle.textContent = title;
  const quizTitle = document.getElementById("quiz-lecture-title");
  if (quizTitle) quizTitle.textContent = title;
  const durationPill = document.getElementById("notes-duration-pill");
  if (durationPill && data.duration) durationPill.textContent = `⏱️ ${secToTs(data.duration)}`;

  // Highlight the active item in the sidebar library
  document.querySelectorAll(".library-item").forEach(item => {
    item.classList.toggle("active", item.dataset.videoId === String(data.video_id));
  });
}



// ── Library & Navigation ──────────────────────────────────────────────────────

function goToMainPage() {
  switchMainView("onboarding");
  closeMobileSidebar();
  const topbarTitle = document.getElementById("topbar-title");
  if (topbarTitle && !currentVideoId) topbarTitle.textContent = "New lecture";
  const input = document.getElementById("youtube-url-input");
  if (input) input.focus();
}

async function loadLibrary() {
  try {
    const res = await fetch("/api/videos", { headers: getAuthHeaders() });
    if (!res.ok) {
      if (res.status === 401) {
        cachedLibraryVideos = [];
        renderLibraryUI([]);
      }
      return;
    }
    const videos = await res.json();
    cachedLibraryVideos = Array.isArray(videos) ? videos : [];

    renderLibraryUI(cachedLibraryVideos);
  } catch (e) {
    console.warn("[Library] Failed to load:", e);
  }
}



function filterLibraryList(query) {
  const term = (query || "").toLowerCase().trim();
  const filtered = !term
    ? cachedLibraryVideos
    : cachedLibraryVideos.filter(v => (v.title || "").toLowerCase().includes(term));
  renderLibraryUI(filtered, Boolean(term));
}

function renderLibraryUI(videos, isFiltered = false) {
  const list = document.getElementById("library-list");
  const emptyEl = document.getElementById("library-empty");
  const countBadge = document.getElementById("library-count-badge");

  if (!list) return;

  if (countBadge) {
    countBadge.textContent = cachedLibraryVideos.length > 0 ? cachedLibraryVideos.length : "";
  }

  if (!videos || videos.length === 0) {
    list.innerHTML = "";
    if (isFiltered) {
      list.innerHTML = `<div class="library-empty"><span>No matching lectures</span></div>`;
    } else if (emptyEl) {
      list.appendChild(emptyEl);
      emptyEl.style.display = "flex";
    }
    return;
  }

  list.innerHTML = videos.map(v => {
    const isActive = String(v.video_id) === String(currentVideoId);
    const date = v.processed_at
      ? new Date(v.processed_at).toLocaleDateString("en-IN", { month: "short", day: "numeric" })
      : "";
    const safeTitle = escapeHtml(v.title || "Untitled");
    return `
      <div class="library-item ${isActive ? "active" : ""}"
           data-video-id="${v.video_id}"
           onclick="handleLibraryCardClick('${v.video_id}')"
           title="${safeTitle}">
        <div class="library-item-thumb">
          <img src="https://img.youtube.com/vi/${v.youtube_video_id}/default.jpg"
               onerror="this.style.display='none'"
               alt="" />
        </div>
        <div class="library-item-meta">
          <div class="library-item-title">${safeTitle}</div>
          <div class="library-item-sub">
            <span>${v.chunk_count} sections</span>
            ${date ? `<span>·</span><span>${date}</span>` : ""}
          </div>
        </div>
        <button class="library-item-delete"
                title="Remove lecture from library"
                onclick="openDeleteVideoModal(event, '${v.video_id}')">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="3 6 5 6 21 6"></polyline>
            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
          </svg>
        </button>
      </div>
    `;
  }).join("");
}

function handleLibraryCardClick(videoId) {
  const video = cachedLibraryVideos.find(v => String(v.video_id) === String(videoId));
  if (video) {
    loadVideoFromLibrary(video.video_id, video.youtube_video_id, video.title, video.chunk_count);
    closeMobileSidebar();
  }
}

// ── Delete Lecture Modals & Logic ─────────────────────────────────────────────

function openDeleteVideoModal(event, videoId, videoTitle = null) {
  if (event) {
    event.stopPropagation();
    event.preventDefault();
  }
  pendingDeleteVideoId = String(videoId);
  const matched = cachedLibraryVideos.find(v => String(v.video_id) === pendingDeleteVideoId);
  pendingDeleteVideoTitle = videoTitle || (matched ? matched.title : "") || "this lecture";

  const preview = document.getElementById("delete-video-title-preview");
  if (preview) preview.textContent = pendingDeleteVideoTitle;

  const modal = document.getElementById("delete-video-modal");
  if (modal) modal.classList.remove("hidden");
}

function closeDeleteVideoModal() {
  const modal = document.getElementById("delete-video-modal");
  if (modal) modal.classList.add("hidden");
  pendingDeleteVideoId = null;
  pendingDeleteVideoTitle = "";
}

function handleActiveVideoDelete(event) {
  if (event) {
    event.stopPropagation();
    event.preventDefault();
  }
  if (!currentVideoId) return;
  openDeleteVideoModal(event, currentVideoId, currentVideoTitle);
}

async function confirmDeleteVideo() {
  if (!pendingDeleteVideoId) return;

  const confirmBtn = document.getElementById("btn-confirm-delete-video");
  const btnText = document.getElementById("delete-confirm-btn-text");
  const originalText = btnText ? btnText.textContent : "Delete Permanently";

  if (confirmBtn) confirmBtn.disabled = true;
  if (btnText) btnText.textContent = "Deleting...";

  const targetId = String(pendingDeleteVideoId);
  const targetTitle = pendingDeleteVideoTitle;

  try {
    let res = await fetch(`/api/videos/${targetId}`, {
      method: "DELETE",
      headers: getAuthHeaders(),
    });

    // Fallback if environment proxy or old server cached 405
    if (res.status === 405) {
      res = await fetch(`/api/videos/${targetId}/delete`, {
        method: "POST",
        headers: getAuthHeaders(),
      });
    }

    if (!res.ok) {
      throw new Error(await parseErrorDetail(res, "Failed to delete video lecture"));
    }

    // If currently active video was deleted, reset workspace state
    if (String(currentVideoId) === targetId) {
      resetActiveWorkspaceState();
      goToMainPage();
    }

    closeDeleteVideoModal();
    await loadLibrary();
    if (currentUser) {
      currentUser.video_count = cachedLibraryVideos.length;
      renderUserWidget(currentUser);
    }
    showToast(`Removed "${targetTitle}"`, "info");

  } catch (err) {
    console.error("[Delete Video] Error:", err);
    showToast(`Failed to delete lecture: ${err.message}`, "error");
  } finally {
    if (confirmBtn) confirmBtn.disabled = false;
    if (btnText) btnText.textContent = originalText;
  }
}


async function loadVideoFromLibrary(videoId, youtubeId, title, chunkCount, isAutoRestore = false) {
  // If already active in workspace, just switch view
  if (String(videoId) === String(currentVideoId) && activeTab) {
    switchMainView("workspace");
    return;
  }

  currentVideoId = String(videoId);
  currentYouTubeId = youtubeId;
  currentVideoTitle = title || `Lecture (${youtubeId})`;
  allTranscriptSegments = [];

  // Save to localStorage for automatic reload persistence
  localStorage.setItem("lecturemind_active_video_id", String(videoId));

  resetQuizToEmptyState();
  const filterInput = document.getElementById("transcript-filter-input");
  if (filterInput) filterInput.value = "";
  const rawContainer = document.getElementById("raw-transcript-text-container");
  if (rawContainer) rawContainer.innerHTML = `<div class="transcript-loading-state">Loading full transcript...</div>`;

  updateUIForLoadedVideo({ video_id: videoId, title: currentVideoTitle, chunk_count: chunkCount });
  switchMainTab("chat");
  switchMainView("workspace");
  initYouTubePlayer(youtubeId);
  renderSuggestions(DEFAULT_SUGGESTIONS);

  const transcriptTitle = document.getElementById("transcript-lecture-title");
  if (transcriptTitle) transcriptTitle.textContent = currentVideoTitle;

  // Parallel fetch: Transcript + Chat History + Saved Notes + Quiz History
  fetchAndDisplayTranscript(videoId);
  fetchAndDisplayChatHistory(videoId);
  fetchAndDisplaySavedNotes(videoId);
  fetchAndDisplayQuizHistory(videoId);
  startTranscriptSync();

  if (!isAutoRestore) {
    showToast(`Loaded "${currentVideoTitle}"`, "info");
  }
}

function renderChatWelcomeState(title, chunkCount) {
  const container = document.getElementById("chat-messages-container");
  if (!container) return;

  const lectureTitle = title || currentVideoTitle || "Current Lecture";
  const safeTitle = escapeHtml(lectureTitle);
  const chunks = chunkCount || (allTranscriptSegments ? allTranscriptSegments.length : 0);
  const chunkText = chunks > 0 ? `<strong>${chunks} sections</strong>` : "full transcript";

  container.innerHTML = `
    <div class="chat-welcome-card">
      <div class="welcome-header">
        <h3 class="welcome-title">Ask anything about this lecture</h3>
        <p class="welcome-subtitle">
          Indexed ${chunkText} for <em>"${safeTitle}"</em> with timestamp citations. Choose a starter prompt or ask your own question below.
        </p>
      </div>

      <div class="welcome-cards-grid">
        <div class="welcome-action-card" onclick="askQuickPrompt('Explain the core concept and main idea of this lecture in simple terms')">
          <div class="action-card-header">
            <span class="action-card-icon"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path><line x1="12" y1="17" x2="12.01" y2="17"></line></svg></span>
            <span class="action-card-title">Core Concept Breakdown</span>
          </div>
          <p class="action-card-desc">Plain-language overview of the lecture's central thesis.</p>
        </div>

        <div class="welcome-action-card" onclick="askQuickPrompt('Summarize all key formulas, terms, and definitions with timestamps')">
          <div class="action-card-header">
            <span class="action-card-icon"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path></svg></span>
            <span class="action-card-title">Definitions &amp; Formulas</span>
          </div>
          <p class="action-card-desc">Extract key terminology, equations, and reference points.</p>
        </div>

        <div class="welcome-action-card" onclick="askQuickPrompt('What are the code examples or practical steps demonstrated in this video?')">
          <div class="action-card-header">
            <span class="action-card-icon"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg></span>
            <span class="action-card-title">Examples &amp; Walkthroughs</span>
          </div>
          <p class="action-card-desc">Step-by-step code snippets and worked demonstrations.</p>
        </div>

        <div class="welcome-action-card" onclick="askQuickPrompt('Give me 3 important interview and exam questions based on this video')">
          <div class="action-card-header">
            <span class="action-card-icon"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 11l3 3L22 4"></path><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"></path></svg></span>
            <span class="action-card-title">Exam &amp; Interview Prep</span>
          </div>
          <p class="action-card-desc">Check understanding with targeted review questions.</p>
        </div>
      </div>
    </div>
  `;
}

async function fetchAndDisplayChatHistory(videoId) {
  const container = document.getElementById("chat-messages-container");
  if (!container) return;

  try {
    const res = await fetch(`/api/chat/history/${videoId}`);
    if (!res.ok) {
      renderChatWelcomeState();
      return;
    }
    const data = await res.json();
    if (String(currentVideoId) !== String(videoId)) return;

    container.innerHTML = ""; // Clear existing

    if (data.history && data.history.length > 0) {
      data.history.forEach(item => {
        appendChatBubble(item.question, "user");
        appendChatBubble(item.answer, "bot", item.cited_timestamps || []);
      });
    } else {
      renderChatWelcomeState();
    }
  } catch (e) {
    console.warn("[Chat History] Could not load past history:", e);
    renderChatWelcomeState();
  }
}


function resetNotesToEmptyState() {
  currentNotesContent = null;
  hideElement(document.getElementById("notes-output"));
  showElement(document.getElementById("notes-empty"));
  hideElement(document.getElementById("notes-loading"));

  // Hide the outline sidebar completely
  const sidebar = document.getElementById("notes-outline-sidebar");
  if (sidebar) {
    sidebar.style.display = "none";
  }
  const navList = document.getElementById("outline-nav-list");
  if (navList) {
    navList.innerHTML = "";
  }
  const countBadge = document.getElementById("outline-count-badge");
  if (countBadge) {
    countBadge.textContent = "0 topics";
  }
  const searchInput = document.getElementById("outline-search-input");
  if (searchInput) {
    searchInput.value = "";
  }

  // Hide export, copy, and outline toggle buttons
  const wrap = document.getElementById("download-notes-wrap");
  if (wrap) wrap.style.display = "none";
  const copyBtn = document.getElementById("btn-copy-notes");
  if (copyBtn) copyBtn.style.display = "none";
  const toggleOutlineBtn = document.getElementById("btn-toggle-outline");
  if (toggleOutlineBtn) toggleOutlineBtn.style.display = "none";
  const outlineExpandTab = document.getElementById("outline-expand-tab");
  if (outlineExpandTab) outlineExpandTab.style.display = "none";

  // Reset generate button text
  const genBtnText = document.getElementById("generate-btn-text");
  if (genBtnText) genBtnText.textContent = "Generate Notes";

  // Clear notes content body
  const body = document.getElementById("notes-content-body");
  if (body) body.innerHTML = "";
}



async function fetchAndDisplaySavedNotes(videoId) {
  // Immediately reset notes UI so no previous lecture's outline or topics linger
  resetNotesToEmptyState();

  try {
    const res = await fetch(`/api/notes/${videoId}?mode=${currentNotesMode}`);
    if (!res.ok) {
      resetNotesToEmptyState();
      return;
    }
    const data = await res.json();
    if (String(currentVideoId) !== String(videoId)) return;

    if (data && data.content && data.content.trim()) {
      currentNotesContent = data.content;
      renderNotesOutput(data.content, data.mode);
    } else {
      resetNotesToEmptyState();
    }
  } catch (e) {
    console.warn("[Notes] Could not load saved notes:", e);
    resetNotesToEmptyState();
  }
}






async function fetchAndDisplayTranscript(videoId) {
  const container = document.getElementById("transcript-segments-container");
  const rawContainer = document.getElementById("raw-transcript-text-container");

  try {
    const res = await fetch(`/api/videos/${videoId}/chunks`);
    if (!res.ok) return;
    const data = await res.json();
    if (String(currentVideoId) !== String(videoId)) return;

    allTranscriptSegments = data.chunks || [];

    if (allTranscriptSegments.length === 0) {
      container.innerHTML = `<div class="transcript-loading-state">No transcript chunks found.</div>`;
      return;
    }

    container.innerHTML = allTranscriptSegments.map(chunk => `
      <div class="transcript-segment-row" onclick="seekTo(${chunk.start_time})">
        <button class="time-pill-btn" title="Seek to ${formatTime(chunk.start_time)}">
          ▶ ${formatTime(chunk.start_time)}
        </button>
        <span class="segment-text">${escapeHtml(chunk.text)}</span>
      </div>
    `).join("");

    cachedRawTranscriptText = data.raw_transcript || allTranscriptSegments.map(c => c.text).join(" ");
    renderFullTranscriptView(allTranscriptSegments, cachedRawTranscriptText);
  } catch (e) {
    console.error("Could not load transcript segments", e);
  }
}

function renderFullTranscriptView(segments, rawFallback) {
  const rawContainer = document.getElementById("raw-transcript-text-container");
  if (!rawContainer) return;

  if (segments && segments.length > 0) {
    rawContainer.innerHTML = `<div class="full-transcript-list">${segments.map(chunk => `
      <div class="full-transcript-entry">
        <button type="button" class="full-transcript-ts" onclick="switchMainTab('chat'); seekTo(${chunk.start_time});" title="Watch from ${formatTime(chunk.start_time)}">
          ▶ ${formatTime(chunk.start_time)}
        </button>
        <div class="full-transcript-text">${escapeHtml(chunk.text)}</div>
      </div>
    `).join("")}</div>`;
  } else if (rawFallback) {
    rawContainer.innerHTML = `<p>${escapeHtml(rawFallback)}</p>`;
  } else {
    rawContainer.innerHTML = `<div class="transcript-loading-state">No transcript available.</div>`;
  }
}

function filterFullTranscript(keyword) {
  const term = (keyword || "").toLowerCase().trim();
  document.querySelectorAll("#raw-transcript-text-container .full-transcript-entry").forEach(entry => {
    entry.style.display = entry.innerText.toLowerCase().includes(term) ? "flex" : "none";
  });
}

async function copyFullTranscript() {
  const txt = allTranscriptSegments.length
    ? allTranscriptSegments.map(c => `[${formatTime(c.start_time)}] ${c.text}`).join("\n\n")
    : cachedRawTranscriptText;
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    const lbl = document.getElementById("copy-transcript-label");
    if (lbl) lbl.textContent = "Copied";
    showToast("Transcript copied to clipboard", "info");
    setTimeout(() => { if (lbl) lbl.textContent = "Copy"; }, 1800);
  } catch {
    showToast("Could not copy transcript", "error");
  }
}

function downloadFullTranscript() {
  const txt = allTranscriptSegments.length
    ? allTranscriptSegments.map(c => `[${formatTime(c.start_time)}] ${c.text}`).join("\n\n")
    : cachedRawTranscriptText;
  if (!txt) return;
  const safeName = (currentVideoTitle || "lecture").replace(/[^a-z0-9]/gi, "_").toLowerCase();
  const blob = new Blob([txt], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeName}_transcript.txt`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast("Transcript downloaded (.txt)", "info");
}

function filterTranscript(keyword) {
  const term = keyword.toLowerCase().trim();
  const rows = document.querySelectorAll(".transcript-segment-row");
  rows.forEach(row => {
    const text = row.innerText.toLowerCase();
    row.style.display = text.includes(term) ? "flex" : "none";
  });
}


// ── AI Chat ────────────────────────────────────────────────────────────────────
async function sendChatMessage() {
  const textarea = document.getElementById("chat-textarea");
  const sendBtn = document.getElementById("send-message-btn");
  const question = textarea.value.trim();

  if (!question || !currentVideoId) return;

  textarea.value = "";
  textarea.style.height = "";
  sendBtn.disabled = true;

  // Append user bubble
  appendChatBubble(question, "user");

  // Show animated bot typing indicator
  const typingId = showTypingIndicator();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: currentVideoId,
        question: question,
      }),
    });

    if (!response.ok) {
      const detail = await parseErrorDetail(response, "Error generating response.");
      removeTypingIndicator(typingId);
      appendChatBubble(detail, "bot", []);
      return;
    }

    const data = await response.json();
    removeTypingIndicator(typingId);
    appendChatBubble(data.answer, "bot", data.cited_timestamps || []);

  } catch (err) {
    removeTypingIndicator(typingId);
    appendChatBubble("Network error. Please check your connection and try again.", "bot", []);
  } finally {
    sendBtn.disabled = false;
    textarea.focus();
  }
}

function askQuickPrompt(promptText) {
  switchMainTab("chat");
  document.getElementById("chat-textarea").value = promptText;
  sendChatMessage();
}

function handleChatKeyDown(event) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendChatMessage();
  }
}

let lastUserPromptText = "";

function scrollChatToBottom() {
  const container = document.getElementById("chat-messages-container");
  if (container) container.scrollTop = container.scrollHeight;
}

function updateChatScrollButton() {
  const container = document.getElementById("chat-messages-container");
  const btn = document.getElementById("chat-scroll-bottom-btn");
  if (!container || !btn) return;
  const distFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight;
  btn.classList.toggle("hidden", distFromBottom < 80);
}

async function copyBotAnswer(btn, rawText) {
  try {
    await navigator.clipboard.writeText(rawText);
    const lbl = btn.querySelector("span");
    if (lbl) lbl.textContent = "Copied";
    btn.classList.add("active");
    setTimeout(() => {
      if (lbl) lbl.textContent = "Copy";
      btn.classList.remove("active");
    }, 1800);
  } catch {
    showToast("Failed to copy response", "error");
  }
}

function regenerateAnswer(questionText) {
  if (!questionText || !currentVideoId) return;
  const ta = document.getElementById("chat-textarea");
  if (!ta) return;
  ta.value = questionText;
  sendChatMessage();
}

function appendChatBubble(text, role, citations = [], pairedQuestion = null) {
  const container = document.getElementById("chat-messages-container");
  if (!container) return;

  const welcomeCard = container.querySelector(".chat-welcome-card");
  if (welcomeCard) {
    welcomeCard.remove();
  }

  const row = document.createElement("div");
  row.className = `chat-bubble-row ${role === "user" ? "user-row" : "bot-row"}`;

  const BOT_MARK_SVG = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7L12 12L22 7L12 2Z"/><path d="M2 17L12 22L22 17"/><path d="M2 12L12 17L22 12"/></svg>`;

  if (role === "bot") {
    const qRef = pairedQuestion || lastUserPromptText;
    row.innerHTML = `
      <div class="bot-avatar">${BOT_MARK_SVG}</div>
      <div class="bubble-content bot-bubble">
        <div class="bot-author">LectureMind</div>
        <div class="bubble-markdown">${renderMarkdownFull(text)}</div>
        ${renderCitationsHtml(citations)}
        <div class="bot-actions-bar">
          <button type="button" class="bot-action-btn js-copy-reply" title="Copy response">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
            <span>Copy</span>
          </button>
          ${qRef ? `<button type="button" class="bot-action-btn js-regen-reply" title="Regenerate response">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"></polyline><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path></svg>
            <span>Regenerate</span>
          </button>` : ""}
          <button type="button" class="bot-action-btn js-thumb-up" title="Helpful" aria-label="Helpful">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>
          </button>
          <button type="button" class="bot-action-btn js-thumb-down" title="Needs improvement" aria-label="Not helpful">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path></svg>
          </button>
        </div>
      </div>
    `;
    const copyBtn = row.querySelector(".js-copy-reply");
    if (copyBtn) copyBtn.addEventListener("click", () => copyBotAnswer(copyBtn, text));
    const regenBtn = row.querySelector(".js-regen-reply");
    if (regenBtn && qRef) regenBtn.addEventListener("click", () => regenerateAnswer(qRef));
    const upBtn = row.querySelector(".js-thumb-up");
    const downBtn = row.querySelector(".js-thumb-down");
    if (upBtn && downBtn) {
      upBtn.addEventListener("click", () => {
        upBtn.classList.toggle("active");
        downBtn.classList.remove("active");
      });
      downBtn.addEventListener("click", () => {
        downBtn.classList.toggle("active");
        upBtn.classList.remove("active");
      });
    }
  } else {
    lastUserPromptText = text;
    row.innerHTML = `
      <div class="bubble-content user-bubble">
        ${escapeHtml(text)}
      </div>
    `;
  }

  container.appendChild(row);
  container.scrollTop = container.scrollHeight;
  updateChatScrollButton();
}

function renderCitationsHtml(citations) {
  if (!citations || citations.length === 0) return "";

  const pills = citations.map(c => `
    <button class="citation-pill" onclick="seekTo(${c.start})" title="Jump to ${c.label} in video">
      <span class="citation-play-icon">▶</span>
      <span>${escapeHtml(c.label)}</span>
    </button>
  `).join("");

  return `<div class="citations-box">${pills}</div>`;
}

function showTypingIndicator() {
  const container = document.getElementById("chat-messages-container");
  const id = `typing-${Date.now()}`;
  const row = document.createElement("div");
  row.className = "chat-bubble-row bot-row";
  row.id = id;
  row.innerHTML = `
    <div class="bot-avatar"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L2 7L12 12L22 7L12 2Z"/><path d="M2 17L12 22L22 17"/><path d="M2 12L12 17L22 12"/></svg></div>
    <div class="bubble-content bot-bubble">
      <div class="typing-dots">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>
  `;
  container.appendChild(row);
  container.scrollTop = container.scrollHeight;
  return id;
}

function removeTypingIndicator(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}


// ── Tab & View Navigation ──────────────────────────────────────────────────────
function switchMainView(view) {
  const onboarding = document.getElementById("onboarding-view");
  const workspace = document.getElementById("study-workspace");

  if (view === "workspace") {
    hideElement(onboarding);
    showElement(workspace);
  } else {
    showElement(onboarding);
    hideElement(workspace);
  }
}

function switchMainTab(tabKey) {
  if (!currentVideoId && tabKey !== "chat") {
    showToast("Please select or analyze a lecture first.", "info");
    return;
  }

  activeTab = tabKey;

  if (currentVideoId) {
    switchMainView("workspace");
  }

  const workspace = document.getElementById("study-workspace");
  if (workspace) {
    workspace.classList.remove("mode-chat", "mode-notes", "mode-quiz", "mode-transcript");
    workspace.classList.add(`mode-${tabKey}`);
  }

  // Update sidebar nav items
  document.querySelectorAll(".sidebar-nav .nav-item").forEach(item => item.classList.remove("active"));
  const activeNav = document.getElementById(`nav-${tabKey}`);
  if (activeNav) activeNav.classList.add("active");

  // Update panels
  document.querySelectorAll(".tab-content-panel").forEach(panel => panel.classList.remove("active"));
  const targetPanel = document.getElementById(`panel-${tabKey}`);
  if (targetPanel) targetPanel.classList.add("active");

  // If notes opened, ensure saved notes are loaded if not yet present
  if (tabKey === "notes") {
    const notesCanvas = document.querySelector(".dedicated-notes-canvas");
    if (notesCanvas) notesCanvas.scrollTop = 0;
    if (currentVideoId && !currentNotesContent) {
      fetchAndDisplaySavedNotes(currentVideoId);
    }
  } else if (tabKey === "quiz") {
    const quizCanvas = document.querySelector(".dedicated-quiz-canvas");
    if (quizCanvas) quizCanvas.scrollTop = 0;
  }
  closeMobileSidebar();
}


function renderSuggestions(suggestions) {
  const container = document.getElementById("suggestion-chips-container");
  if (!container) return;
  container.innerHTML = "";

  suggestions.forEach(text => {
    const pill = document.createElement("button");
    pill.className = "suggestion-pill";
    pill.textContent = text;
    pill.onclick = () => {
      document.getElementById("chat-textarea").value = text;
      sendChatMessage();
    };
    container.appendChild(pill);
  });
}


// ── Modal & UI Helpers ─────────────────────────────────────────────────────────
function openNewVideoModal() {
  showElement(document.getElementById("new-video-modal"));
  const input = document.getElementById("modal-url-input");
  input.value = "";
  input.focus();
}

function closeNewVideoModal() {
  hideElement(document.getElementById("new-video-modal"));
}

function toggleSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (!sidebar) return;
  if (window.innerWidth <= 900) {
    toggleMobileSidebar();
    return;
  }
  sidebar.classList.toggle("collapsed");
}

function toggleMobileSidebar() {
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("mobile-sidebar-backdrop");
  if (!sidebar) return;
  const open = sidebar.classList.toggle("mobile-open");
  if (backdrop) backdrop.classList.toggle("hidden", !open);
}

function closeMobileSidebar() {
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("mobile-sidebar-backdrop");
  if (sidebar) sidebar.classList.remove("mobile-open");
  if (backdrop) backdrop.classList.add("hidden");
}

function toggleSidebarIfCollapsed(event) {
  if (event) event.stopPropagation();
  const sidebar = document.getElementById("sidebar");
  if (sidebar && sidebar.classList.contains("collapsed")) {
    toggleSidebar();
  } else {
    goToMainPage();
  }
}




function showBannerError(elId, msg) {
  const el = document.getElementById(elId);
  if (el) {
    el.textContent = msg;
    showElement(el);
  }
}

function showToast(message, type = "info") {
  const toast = document.getElementById("toast-notification");
  toast.textContent = message;
  showElement(toast);
  setTimeout(() => hideElement(toast), 3500);
}

function showElement(el) {
  if (el) el.classList.remove("hidden");
}

function hideElement(el) {
  if (el) el.classList.add("hidden");
}

function formatTime(seconds) {
  const s = Math.floor(seconds);
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem < 10 ? "0" : ""}${rem}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function parseErrorDetail(resp, fallback = "Request failed.") {
  try {
    const raw = await resp.text();
    if (!raw) return fallback;
    try {
      const parsed = JSON.parse(raw);
      return parsed.detail || parsed.message || fallback;
    } catch {
      return raw.slice(0, 200) || fallback;
    }
  } catch {
    return fallback;
  }
}

function resetActiveWorkspaceState() {
  currentVideoId = null;
  currentYouTubeId = null;
  currentVideoTitle = null;
  allTranscriptSegments = [];
  cachedRawTranscriptText = "";
  lastUserPromptText = "";
  lastActiveSegmentIdx = -1;
  if (transcriptSyncInterval) {
    clearInterval(transcriptSyncInterval);
    transcriptSyncInterval = null;
  }
  isPlayerReady = false;
  if (typeof localStorage !== "undefined") {
    localStorage.removeItem("lecturemind_active_video_id");
  }

  const topbarTitle = document.getElementById("topbar-title");
  if (topbarTitle) topbarTitle.textContent = "New lecture";
  const sidebarTitle = document.getElementById("sidebar-video-title");
  if (sidebarTitle) sidebarTitle.textContent = "No lecture selected";
  const sidebarChunks = document.getElementById("sidebar-video-chunks");
  if (sidebarChunks) sidebarChunks.textContent = "Paste a URL to begin";
  const activeDeleteBtn = document.getElementById("active-video-delete-btn");
  if (activeDeleteBtn) activeDeleteBtn.classList.add("hidden");

  if (youtubePlayer && typeof youtubePlayer.stopVideo === "function") {
    try { youtubePlayer.stopVideo(); } catch (e) {}
  }

  const filterInput = document.getElementById("transcript-filter-input");
  if (filterInput) filterInput.value = "";
  const fullFilter = document.getElementById("full-transcript-search");
  if (fullFilter) fullFilter.value = "";
  const libFilter = document.getElementById("library-search-input");
  if (libFilter) libFilter.value = "";
  const segContainer = document.getElementById("transcript-segments-container");
  if (segContainer) segContainer.innerHTML = `<div class="transcript-loading-state">Transcript synchronized with playback...</div>`;
  const rawContainer = document.getElementById("raw-transcript-text-container");
  if (rawContainer) rawContainer.innerHTML = `<div class="transcript-loading-state">Load a video to view the full transcript.</div>`;
  const histSec = document.getElementById("quiz-history-section");
  if (histSec) histSec.classList.add("hidden");
  const histList = document.getElementById("quiz-history-list");
  if (histList) histList.innerHTML = "";
  const progressBar = document.getElementById("notes-reading-progress-bar");
  if (progressBar) progressBar.style.width = "0%";

  resetNotesToEmptyState();
  resetQuizToEmptyState();
  const chatContainer = document.getElementById("chat-messages-container");
  if (chatContainer) chatContainer.innerHTML = "";
}

function formatMarkdown(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/^[\*\-] (.+)$/gm, "<li>$1</li>")
    .replace(/(<li>.*<\/li>\n?)+/g, (match) => `<ul>${match}</ul>`)
    .replace(/\n/g, "<br>");
}

// ── Phase 2: Smart Notes ───────────────────────────────────────────────────────

function setNotesMode(mode) {
  currentNotesMode = mode;
  document.querySelectorAll("#notes-mode-toggle .mode-pill").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  if (currentVideoId) {
    fetchAndDisplaySavedNotes(currentVideoId);
  }
}


async function generateNotes() {
  if (!currentVideoId) {
    showToast("Please load a video first.", "error");
    return;
  }

  const previousNotes = currentNotesContent;

  // Show loading, hide others and outline
  showElement(document.getElementById("notes-loading"));
  hideElement(document.getElementById("notes-empty"));
  hideElement(document.getElementById("notes-output"));
  const sidebar = document.getElementById("notes-outline-sidebar");
  if (sidebar) sidebar.style.display = "none";
  const copyBtn = document.getElementById("btn-copy-notes");
  if (copyBtn) copyBtn.style.display = "none";
  const wrap = document.getElementById("download-notes-wrap");
  if (wrap) wrap.style.display = "none";
  document.getElementById("generate-notes-btn").disabled = true;

  try {
    const resp = await fetch("/api/notes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: String(currentVideoId), mode: currentNotesMode }),
    });

    if (!resp.ok) {
      throw new Error(await parseErrorDetail(resp, "Notes generation failed."));
    }

    const data = await resp.json();
    currentNotesContent = data.content;

    // Render Markdown
    renderNotesOutput(data.content, data.mode);
    showToast(`${data.mode === "summary" ? "Summary" : "Detailed"} notes generated!`, "info");

  } catch (err) {
    showToast(`Error: ${err.message}`, "error");
    if (previousNotes) {
      currentNotesContent = previousNotes;
      renderNotesOutput(previousNotes, currentNotesMode);
    } else {
      resetNotesToEmptyState();
    }
  } finally {
    hideElement(document.getElementById("notes-loading"));
    document.getElementById("generate-notes-btn").disabled = false;
  }
}


function renderNotesOutput(markdownContent, mode) {
  const body = document.getElementById("notes-content-body");
  const badge = document.getElementById("notes-mode-badge");
  const tsLabel = document.getElementById("notes-generated-at");
  const outputCard = document.getElementById("notes-output");
  const downloadWrap = document.getElementById("download-notes-wrap");
  const copyBtn = document.getElementById("btn-copy-notes");
  const genBtnText = document.getElementById("generate-btn-text");

  if (badge) {
    badge.textContent = mode === "summary" ? "Quick Summary" : "Detailed Notes";
    badge.className = `notes-mode-badge ${mode === "detailed" ? "badge-detailed" : ""}`;
  }
  if (tsLabel) tsLabel.textContent = `Synthesized ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  if (genBtnText) genBtnText.textContent = "Regenerate Notes";

  body.innerHTML = renderMarkdownFull(markdownContent);
  enhanceResizableTables(body);

  // Generate dynamic Table of Contents Outline
  generateTableOfContents();

  hideElement(document.getElementById("notes-empty"));
  showElement(outputCard);
  if (downloadWrap) downloadWrap.style.display = "flex";
  if (copyBtn) copyBtn.style.display = "inline-flex";
}

function generateTableOfContents() {
  const body = document.getElementById("notes-content-body");
  const navList = document.getElementById("outline-nav-list");
  const sidebar = document.getElementById("notes-outline-sidebar");
  const countBadge = document.getElementById("outline-count-badge");
  const toggleBtn = document.getElementById("btn-toggle-outline");
  const expandTab = document.getElementById("outline-expand-tab");

  if (!body || !navList || !sidebar) return;

  const headings = body.querySelectorAll("h2, h3");
  if (headings.length === 0) {
    sidebar.style.display = "none";
    if (toggleBtn) toggleBtn.style.display = "none";
    if (expandTab) expandTab.style.display = "none";
    return;
  }

  sidebar.style.display = "flex";
  sidebar.classList.remove("collapsed");
  if (toggleBtn) toggleBtn.style.display = "inline-flex";
  if (expandTab) expandTab.style.display = "none";
  const label = document.getElementById("btn-toggle-outline-label");
  if (label) label.textContent = "Outline";

  navList.innerHTML = "";
  if (countBadge) countBadge.textContent = `${headings.length} topics`;

  headings.forEach((h, index) => {
    const id = `toc-sec-${index}`;
    h.id = id;
    const isH3 = h.tagName.toLowerCase() === "h3";
    const text = h.textContent.replace(/^\d+[\.\)]\s+/, "").trim() || h.textContent.trim();
    const safeText = escapeHtml(text);

    const item = document.createElement("a");
    item.className = `outline-nav-item ${isH3 ? "level-3" : "level-2"}`;
    item.dataset.targetId = id;
    item.innerHTML = `
      <span class="outline-item-num">${index + 1}.</span>
      <span class="outline-item-text" title="${safeText}">${safeText}</span>
    `;
    item.onclick = (e) => {
      e.preventDefault();
      document.querySelectorAll(".outline-nav-item").forEach(el => el.classList.remove("active"));
      item.classList.add("active");
      const targetEl = document.getElementById(id);
      if (targetEl) {
        targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    };

    navList.appendChild(item);
  });
}

function toggleNotesOutline() {
  const sidebar = document.getElementById("notes-outline-sidebar");
  const label = document.getElementById("btn-toggle-outline-label");
  const expandTab = document.getElementById("outline-expand-tab");
  if (!sidebar) return;

  sidebar.classList.toggle("collapsed");
  const isCollapsed = sidebar.classList.contains("collapsed");
  if (label) {
    label.textContent = isCollapsed ? "Show Outline" : "Outline";
  }
  if (expandTab) {
    expandTab.style.display = isCollapsed ? "inline-flex" : "none";
  }
}


function filterOutlineSections() {
  const query = (document.getElementById("outline-search-input")?.value || "").toLowerCase().trim();
  document.querySelectorAll(".outline-nav-item").forEach(item => {
    const text = item.textContent.toLowerCase();
    item.style.display = text.includes(query) ? "flex" : "none";
  });
}


async function copyFullNotes() {
  if (!currentNotesContent) return;
  try {
    await navigator.clipboard.writeText(currentNotesContent);
    const label = document.getElementById("copy-notes-label");
    if (label) label.textContent = "Copied";
    showToast("Notes copied to clipboard", "info");
    setTimeout(() => {
      if (label) label.textContent = "Copy";
    }, 2000);
  } catch (e) {
    showToast("Could not copy notes to clipboard", "error");
  }
}


function toggleDownloadMenu() {
  const menu = document.getElementById("download-menu");
  menu.style.display = menu.style.display === "none" ? "block" : "none";
}

// Close the dropdown when clicking outside
document.addEventListener("click", function(e) {
  const wrap = document.getElementById("download-notes-wrap");
  if (wrap && !wrap.contains(e.target)) {
    const menu = document.getElementById("download-menu");
    if (menu) menu.style.display = "none";
  }
});

async function downloadNotes(format = "md") {
  if (!currentNotesContent) return;

  const safeName = (currentVideoTitle || "lecture").replace(/[^a-z0-9]/gi, "_").toLowerCase();

  // Close dropdown
  const menu = document.getElementById("download-menu");
  if (menu) menu.style.display = "none";

  // ── Markdown: client-side blob download ────────────────────────────────────
  if (format === "md") {
    const filename = `${safeName}_${currentNotesMode}_notes.md`;
    const blob = new Blob([currentNotesContent], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast(`Downloaded ${filename}`, "info");
    return;
  }

  // ── PDF / DOCX: server-side generation ────────────────────────────────────
  const downloadBtn = document.getElementById("download-notes-btn");
  if (downloadBtn) downloadBtn.disabled = true;
  showToast(`Generating ${format.toUpperCase()}…`, "info");
  try {
    const resp = await fetch("/api/notes/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content: currentNotesContent,
        title: currentVideoTitle || "Lecture Notes",
        format: format,
      }),
    });

    if (!resp.ok) {
      throw new Error(await parseErrorDetail(resp, "Download failed."));
    }

    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${safeName}_${currentNotesMode}_notes.${format}`;
    document.body.appendChild(a); a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast(`Downloaded as ${format.toUpperCase()}!`, "info");
  } catch (err) {
    showToast(`Error: ${err.message}`, "error");
  } finally {
    if (downloadBtn) downloadBtn.disabled = false;
  }
}

// Convert "M:SS" timestamp string to seconds
function tsToSec(tsStr) {
  const parts = tsStr.split(":").map(Number);
  return parts.length === 2 ? parts[0] * 60 + parts[1] : parts[0] * 3600 + parts[1] * 60 + parts[2];
}

// Simple, robust syntax highlighting for lecture code blocks
function highlightPythonSyntax(rawCode) {
  const escaped = String(rawCode ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  const tokenRegex = /(#[^\n]*)|(["'])(?:(?=(\\?))\3.)*?\2|\b(from|import|def|class|return|if|elif|else|for|while|in|as|with|try|except|finally|raise|yield|async|await|lambda|pass|break|continue|True|False|None|self|print)\b/g;
  return escaped.replace(tokenRegex, (match, comment, quote, _esc, keyword) => {
    if (comment) return `<span class="tok-comment">${comment}</span>`;
    if (quote) return `<span class="tok-str">${match}</span>`;
    if (keyword) return `<span class="tok-kw">${keyword}</span>`;
    return match;
  });
}

// Full Markdown renderer (supports headings, bold, italic, lists, tables, fenced code, hr)
function renderMarkdownFull(text) {
  if (!text) return "";
  text = String(text).replace(/\r\n/g, "\n").replace(/\r/g, "\n");

  // ── 0. Protect fenced code blocks & inline code BEFORE math/markdown rules ─
  const codeBlockStash = [];
  let codeBlockCounter = 0;
  text = text.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    codeBlockCounter++;
    const idx = codeBlockStash.length;
    const blockId = `notes-code-${Date.now()}-${codeBlockCounter}`;
    const displayLang = (lang || "python").toUpperCase();
    const cleanCode = code.trim();
    const highlightedCode = (lang.toLowerCase() === "python" || !lang)
      ? highlightPythonSyntax(cleanCode)
      : escapeHtml(cleanCode);

    codeBlockStash.push(
      `<div class="notes-code-block" id="${blockId}">` +
        `<div class="code-block-header">` +
          `<span class="code-lang-label"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="16 18 22 12 16 6"></polyline><polyline points="8 6 2 12 8 18"></polyline></svg> ${escapeHtml(displayLang)}</span>` +
          `<button class="code-copy-btn" onclick="copyCodeBlock('${blockId}')" title="Copy code">` +
            `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">` +
              `<rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>` +
              `<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>` +
            `</svg>` +
            `<span>Copy Code</span>` +
          `</button>` +
        `</div>` +
        `<pre class="code-pre"><code class="code-content">${highlightedCode}</code></pre>` +
      `</div>`
    );
    return `%%CODEBLOCK_${idx}%%`;
  });

  const inlineCodeStash = [];
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodeStash.length;
    inlineCodeStash.push(`<code>${escapeHtml(code)}</code>`);
    return `%%INLINECODE_${idx}%%`;
  });

  // ── 1. Extract and protect ALL LaTeX math BEFORE HTML escaping ────────────
  const mathStash = [];

  function stashMath(raw, displayMode) {
    const idx = mathStash.length;
    mathStash.push({ raw, displayMode });
    return `%%MATH_${idx}%%`;
  }

  // Protect display math first ($$...$$) — multi-line, no HTML escape
  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, inner) => stashMath(inner.trim(), true));

  // Protect inline math ($...$) — single-line only, not empty
  text = text.replace(/\$([^\n$]+?)\$/g, (_, inner) => stashMath(inner.trim(), false));

  // ── 2. Now safe to escape remaining HTML ───────────────────────────────────
  let html = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  // ── 3. Headings ──
  html = html
    .replace(/^#### (.+)$/gm, "<h4>$1</h4>")
    .replace(/^### (.+)$/gm, "<h3>$1</h3>")
    .replace(/^## (.+)$/gm,  "<h2>$1</h2>")
    .replace(/^# (.+)$/gm,   "<h1>$1</h1>");

  // ── 4. Inline formatting ──
  html = html
    .replace(/\*\*\*(.+?)\*\*\*/g, "<strong><em>$1</em></strong>")
    .replace(/\*\*(.+?)\*\*/g,     "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g,         "<em>$1</em>");

  // ── 5. Horizontal rules ──
  html = html.replace(/^---$/gm, "<hr>");

  // ── 6. Tables ──
  html = html.replace(/((?:^\|.+\|\n?)+)/gm, (block) => {
    const rows = block.trim().split("\n");
    if (rows.length < 2) return block;

    let tableHtml = '<table class="notes-table">';
    let inBody = false;

    rows.forEach((row, i) => {
      if (/^\|[-:\s|]+\|$/.test(row.trim())) {
        if (!inBody) { tableHtml += "<tbody>"; inBody = true; }
        return;
      }
      const cells = row.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      if (i === 0) {
        tableHtml += `<thead><tr>${cells.map(c => `<th>${c}</th>`).join("")}</tr></thead>`;
      } else {
        if (!inBody) { tableHtml += "<tbody>"; inBody = true; }
        tableHtml += `<tr>${cells.map(c => `<td>${c}</td>`).join("")}</tr>`;
      }
    });

    if (inBody) tableHtml += "</tbody>";
    tableHtml += "</table>";
    return `<div class="notes-table-wrap">${tableHtml}</div>`;
  });

  // ── 7. Blockquotes (> text) ──
  html = html.replace(/((?:^&gt;.+\n?)+)/gm, (block) => {
    const inner = block
      .split("\n")
      .filter(l => l.trim())
      .map(l => l.replace(/^&gt;\s?/, ""))
      .join(" ");
    return `<blockquote>${inner}</blockquote>`;
  });

  // ── 8. Lists ──
  html = html
    .replace(/^\d+\. (.+)$/gm, "<li class='ordered'>$1</li>")
    .replace(/^[*\-] (.+)$/gm,  "<li>$1</li>")
    .replace(/((?:<li[^>]*>.*<\/li>\n?)+)/g, m => {
      const isOrdered = m.includes("class='ordered'");
      const tag = isOrdered ? "ol" : "ul";
      return `<${tag}>${m}</${tag}>`;
    });

  // ── 9. Timestamps & ranges ([2:05] or [0:00 - 3:04]) → clickable pills ──
  html = html.replace(/\[(\d{1,2}:\d{2}(?::\d{2})?)(?:\s*[-–]\s*(\d{1,2}:\d{2}(?::\d{2})?))?\]/g, (_, startTs, endTs) => {
    const label = endTs ? `${startTs} – ${endTs}` : startTs;
    return `<button class="ts-pill inline-ts" onclick="seekTo(tsToSec('${startTs}'))" title="Jump to ${startTs} in video">▶ ${label}</button>`;
  });

  // ── 10. Newlines → <br> (outside block elements) ──
  html = html.replace(/\n/g, "<br>");

  // ── 11. Clean up <br> injected inside block tags ──
  html = html
    .replace(/<br>\s*(<\/?(?:table|thead|tbody|tr|th|td|ul|ol|li|h[1-4]|pre|div|hr|blockquote)[^>]*>)/gi, "$1")
    .replace(/(<\/?(?:table|thead|tbody|tr|th|td|ul|ol|li|h[1-4]|pre|div|hr|blockquote)[^>]*>)\s*<br>/gi, "$1");

  // ── 12. Restore stashed LaTeX math, inline code, and code blocks ────────────
  html = html.replace(/%%MATH_(\d+)%%/g, (_, idx) => {
    const { raw, displayMode } = mathStash[parseInt(idx)];
    try {
      if (typeof katex !== "undefined") {
        return katex.renderToString(raw, {
          displayMode,
          throwOnError: false,
          output: "html",
        });
      }
    } catch (e) {
      console.warn("[KaTeX] Render error:", e.message, raw);
    }
    return displayMode
      ? `<span class="math-display">\\[${escapeHtml(raw)}\\]</span>`
      : `<span class="math-inline">\\(${escapeHtml(raw)}\\)</span>`;
  });

  html = html.replace(/%%INLINECODE_(\d+)%%/g, (_, idx) => inlineCodeStash[parseInt(idx)]);
  html = html.replace(/(?:<br>)?%%CODEBLOCK_(\d+)%%(?:<br>)?/g, (_, idx) => codeBlockStash[parseInt(idx)]);

  return html;

}


// ── Phase 2: Practice Quiz ────────────────────────────────────────────────────

function setQuizNum(num) {
  currentQuizNum = num;
  document.querySelectorAll("#quiz-num-toggle .mode-pill").forEach(btn => {
    btn.classList.toggle("active", parseInt(btn.dataset.num) === num);
  });
}

async function generateQuiz() {
  if (!currentVideoId) {
    showToast("Please load a video first.", "error");
    return;
  }

  // Reset state
  userQuizAnswers = {};
  currentQuizId = null;
  currentQuizQuestions = [];

  // Show loading
  showElement(document.getElementById("quiz-loading"));
  hideElement(document.getElementById("quiz-empty"));
  hideElement(document.getElementById("quiz-questions-area"));
  hideElement(document.getElementById("quiz-results-area"));
  document.getElementById("generate-quiz-btn").disabled = true;

  try {
    const resp = await fetch("/api/quiz/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: String(currentVideoId), num_questions: currentQuizNum }),
    });

    if (!resp.ok) {
      throw new Error(await parseErrorDetail(resp, "Quiz generation failed."));
    }

    const data = await resp.json();
    currentQuizId = data.quiz_id;
    currentQuizQuestions = data.questions;

    renderQuizQuestions(data.questions);
    showToast(`Generated ${data.total}-question quiz!`, "info");

  } catch (err) {
    showToast(`Error: ${err.message}`, "error");
    showElement(document.getElementById("quiz-empty"));
  } finally {
    hideElement(document.getElementById("quiz-loading"));
    document.getElementById("generate-quiz-btn").disabled = false;
  }
}

function renderQuizQuestions(questions) {
  const container = document.getElementById("quiz-questions-list");
  container.innerHTML = "";

  questions.forEach((q, qi) => {
    const card = document.createElement("div");
    card.className = "quiz-question-card";
    card.id = `quiz-q-${q.id}`;

    const optionsHtml = q.options.map((opt, idx) => `
      <label class="quiz-option-label" id="opt-${q.id}-${idx}">
        <input
          type="radio"
          name="quiz_q_${q.id}"
          value="${idx}"
          onchange="selectQuizAnswer(${q.id}, ${idx})"
          class="quiz-radio"
        />
        <span class="option-letter">${String.fromCharCode(65 + idx)}</span>
        <span class="option-text">${escapeHtml(opt)}</span>
      </label>
    `).join("");

    card.innerHTML = `
      <div class="quiz-question-header">
        <span class="quiz-q-num">Q${qi + 1}</span>
        <span class="quiz-q-text">${escapeHtml(q.question)}</span>
      </div>
      <div class="quiz-options-group" id="opts-${q.id}">
        ${optionsHtml}
      </div>
    `;

    container.appendChild(card);
  });

  updateAnsweredCount();
  const submitBtn = document.getElementById("quiz-submit-btn");
  if (submitBtn) submitBtn.disabled = false;
  showElement(document.getElementById("quiz-questions-area"));
  hideElement(document.getElementById("quiz-empty"));
}

function selectQuizAnswer(questionId, selectedIndex) {
  userQuizAnswers[String(questionId)] = selectedIndex;
  updateAnsweredCount();

  // Visual highlight of selected option
  const group = document.getElementById(`opts-${questionId}`);
  if (group) {
    group.querySelectorAll(".quiz-option-label").forEach(label => {
      label.classList.remove("selected");
    });
    const selectedLabel = document.getElementById(`opt-${questionId}-${selectedIndex}`);
    if (selectedLabel) selectedLabel.classList.add("selected");
  }
}

function updateAnsweredCount() {
  const total = currentQuizQuestions.length;
  const answered = Object.keys(userQuizAnswers).length;
  const counter = document.getElementById("quiz-answered-count");
  if (counter) counter.textContent = `${answered} / ${total} answered`;
}

async function submitQuiz() {
  if (!currentQuizId) return;

  const total = currentQuizQuestions.length;
  const answered = Object.keys(userQuizAnswers).length;
  if (answered < total) {
    showToast(`Please answer all ${total} questions before submitting.`, "error");
    return;
  }

  document.getElementById("quiz-submit-btn").disabled = true;

  try {
    const resp = await fetch("/api/quiz/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        quiz_id: currentQuizId,
        video_id: String(currentVideoId),
        answers: userQuizAnswers,
      }),
    });

    if (!resp.ok) {
      throw new Error(await parseErrorDetail(resp, "Submission failed."));
    }

    const results = await resp.json();
    renderQuizResults(results);

  } catch (err) {
    showToast(`Error: ${err.message}`, "error");
    document.getElementById("quiz-submit-btn").disabled = false;
  }
}

function renderQuizResults(results) {
  const { percentage, correct_count, total, per_question } = results;

  // Animate score ring
  const ring = document.getElementById("score-ring-fill");
  const circumference = 314;
  const offset = circumference - (circumference * percentage / 100);
  ring.style.strokeDashoffset = offset;
  ring.style.stroke = percentage >= 70 ? "#22C55E" : percentage >= 40 ? "#F59E0B" : "#EF4444";

  document.getElementById("score-percent-display").textContent = `${percentage}%`;
  document.getElementById("score-correct").textContent = correct_count;
  document.getElementById("score-wrong").textContent = total - correct_count;
  document.getElementById("score-total").textContent = total;

  // Per-question breakdown
  const list = document.getElementById("quiz-results-list");
  list.innerHTML = "";

  per_question.forEach((pq, idx) => {
    const item = document.createElement("div");
    item.className = `quiz-result-item ${pq.is_correct ? "result-correct" : "result-wrong"}`;

    const tsButton = pq.timestamp > 0
      ? `<button class="ts-pill inline-ts" onclick="seekTo(${pq.timestamp})">▶ ${formatTime(pq.timestamp)}</button>`
      : "";

    const badgeIcon = pq.is_correct
      ? `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><polyline points="20 6 9 17 4 12"></polyline></svg>`
      : `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>`;

    item.innerHTML = `
      <div class="result-header">
        <span class="result-badge ${pq.is_correct ? "is-correct" : "is-wrong"}">${badgeIcon}</span>
        <span class="result-q-num">Q${idx + 1}</span>
        <span class="result-q-text">${escapeHtml(pq.question)}</span>
        ${tsButton}
      </div>
      <div class="result-options">
        ${pq.options.map((opt, i) => `
          <div class="result-option ${i === pq.correct_index ? "correct-opt" : i === pq.selected_index && !pq.is_correct ? "wrong-opt" : ""}">
            <span class="option-letter">${String.fromCharCode(65 + i)}</span>
            <span>${escapeHtml(opt)}</span>
            ${i === pq.correct_index ? '<span class="opt-tag correct-tag">Correct</span>' : ""}
            ${i === pq.selected_index && !pq.is_correct ? '<span class="opt-tag wrong-tag">Your answer</span>' : ""}
          </div>
        `).join("")}
      </div>
      <div class="result-explanation">
        <span class="exp-icon"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg></span>
        <span>${escapeHtml(pq.explanation)}</span>
      </div>
    `;

    list.appendChild(item);
  });

  hideElement(document.getElementById("quiz-questions-area"));
  showElement(document.getElementById("quiz-results-area"));

  const grade = percentage >= 80 ? "Strong score." : percentage >= 60 ? "Solid attempt." : "Review the explanations below.";
  showToast(`${grade} ${percentage}% (${correct_count}/${total})`, "info");
  if (currentVideoId) fetchAndDisplayQuizHistory(currentVideoId);
}

async function fetchAndDisplayQuizHistory(videoId) {
  const sec = document.getElementById("quiz-history-section");
  const list = document.getElementById("quiz-history-list");
  if (!sec || !list || !videoId) return;
  try {
    const res = await fetch(`/api/quiz/history/${videoId}`);
    if (!res.ok) return;
    const data = await res.json();
    if (String(currentVideoId) !== String(videoId)) return;
    const completed = (data.attempts || []).filter(a => a.submitted && a.percentage !== null);
    if (completed.length === 0) {
      sec.classList.add("hidden");
      list.innerHTML = "";
      return;
    }
    list.innerHTML = completed.slice(0, 6).map(a => {
      const dt = a.created_at ? new Date(a.created_at).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
      return `
        <div class="quiz-history-row">
          <span class="quiz-history-score">${a.percentage}% (${a.num_questions} questions)</span>
          <span class="quiz-history-meta">${escapeHtml(dt)}</span>
        </div>
      `;
    }).join("");
    sec.classList.remove("hidden");
  } catch (e) {
    console.warn("[Quiz History] Error:", e);
  }
}

function resetQuizToEmptyState() {
  userQuizAnswers = {};
  currentQuizId = null;
  currentQuizQuestions = [];
  hideElement(document.getElementById("quiz-loading"));
  hideElement(document.getElementById("quiz-results-area"));
  hideElement(document.getElementById("quiz-questions-area"));
  showElement(document.getElementById("quiz-empty"));
  const qList = document.getElementById("quiz-questions-list");
  if (qList) qList.innerHTML = "";
  const rList = document.getElementById("quiz-results-list");
  if (rList) rList.innerHTML = "";
  const genBtn = document.getElementById("generate-quiz-btn");
  if (genBtn) genBtn.disabled = false;
  const subBtn = document.getElementById("quiz-submit-btn");
  if (subBtn) subBtn.disabled = false;
}

function retakeQuiz() {
  resetQuizToEmptyState();
}


// ── Theme Switcher (ThetaWave Light / Obsidian Dark) ──────────────────────────
function initTheme() {
  const raw = localStorage.getItem("lecturemind_theme") || "light";
  const savedTheme = raw === "dark" ? "obsidian" : raw;
  applyTheme(savedTheme);
}

function toggleTheme() {
  const isLight = document.body.classList.contains("theme-light");
  const newTheme = isLight ? "obsidian" : "light";
  applyTheme(newTheme);
  localStorage.setItem("lecturemind_theme", newTheme);
  showToast(`Switched to ${newTheme === "light" ? "Light" : "Dark"} mode`);
}

function applyTheme(themeName) {
  const iconContainer = document.getElementById("theme-icon-container");
  const label = document.getElementById("theme-toggle-label");
  const isLight = themeName === "light";

  if (isLight) {
    document.body.classList.remove("theme-obsidian");
    document.body.classList.add("theme-light");
    if (label) label.textContent = "Dark Mode";
    if (iconContainer) {
      iconContainer.innerHTML = `
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
        </svg>
      `;
    }
  } else {
    document.body.classList.remove("theme-light");
    document.body.classList.add("theme-obsidian");
    if (label) label.textContent = "Light Mode";
    if (iconContainer) {
      iconContainer.innerHTML = `
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="12" cy="12" r="5"></circle>
          <line x1="12" y1="1" x2="12" y2="3"></line>
          <line x1="12" y1="21" x2="12" y2="23"></line>
          <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
          <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
          <line x1="1" y1="12" x2="3" y2="12"></line>
          <line x1="21" y1="12" x2="23" y2="12"></line>
          <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
          <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
        </svg>
      `;
    }
  }
}

function copyCodeBlock(blockId) {
  const container = document.getElementById(blockId);
  if (!container) return;
  const codeEl = container.querySelector(".code-content");
  if (!codeEl) return;
  const text = codeEl.innerText;
  const btn = container.querySelector(".code-copy-btn");
  if (!btn || btn.classList.contains("copied")) return;
  navigator.clipboard.writeText(text).then(() => {
    const origHtml = btn.innerHTML;
    btn.innerHTML = `<span>✓ Copied</span>`;
    btn.classList.add("copied");
    setTimeout(() => {
      btn.innerHTML = origHtml;
      btn.classList.remove("copied");
    }, 2000);
  }).catch(() => {
    showToast("Failed to copy code", "error");
  });
}

// ── Stretchable Panels, Width Presets, Composer & Table Column Resizers ────────
function applyNotesWidth(widthVal, persist = true) {
  const val = widthVal || "100%";
  document.documentElement.style.setProperty("--notes-max-w", val);
  document.querySelectorAll("#notes-width-toggle .width-pill").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.width === val);
  });
  if (persist && typeof localStorage !== "undefined") {
    localStorage.setItem("lecturemind_notes_width", val);
  }
}

function setNotesWidthPreset(widthVal) {
  applyNotesWidth(widthVal, true);
}

function enhanceResizableTables(rootEl) {
  if (!rootEl) return;
  rootEl.querySelectorAll(".notes-table").forEach(table => {
    const ths = Array.from(table.querySelectorAll("thead th"));
    if (ths.length < 2) return;
    ths.forEach((th, idx) => {
      if (idx === ths.length - 1) return;
      const handle = document.createElement("span");
      handle.className = "table-col-resizer";
      handle.title = "Drag to resize column";
      handle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const startX = e.clientX;
        const nextTh = ths[idx + 1];
        const startWidth = th.getBoundingClientRect().width;
        const startNextW = nextTh.getBoundingClientRect().width;
        const pairTotal = startWidth + startNextW;
        const minCol = 100;
        // Lock all current column widths proportionally before adjusting pair
        ths.forEach(h => {
          h.style.width = `${Math.round(h.getBoundingClientRect().width)}px`;
        });
        table.style.tableLayout = "fixed";
        handle.classList.add("active");
        document.body.classList.add("is-resizing-layout");

        function onMove(ev) {
          const delta = ev.clientX - startX;
          const nextW = Math.max(minCol, Math.min(pairTotal - minCol, Math.round(startWidth + delta)));
          const adjNextW = Math.max(minCol, Math.round(pairTotal - nextW));
          th.style.width = `${nextW}px`;
          nextTh.style.width = `${adjNextW}px`;
        }
        function onUp() {
          handle.classList.remove("active");
          document.body.classList.remove("is-resizing-layout");
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          window.removeEventListener("blur", onUp);
        }
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("blur", onUp);
      });
      th.appendChild(handle);
    });
  });
}

function attachDragResize({ handleEl, onDrag, onReset, onStart, onEnd }) {
  if (!handleEl) return;
  handleEl.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const startX = e.clientX;
    handleEl.classList.add("active");
    document.body.classList.add("is-resizing-layout");
    if (onStart) onStart(startX);

    function onMove(ev) {
      onDrag(ev.clientX, startX);
    }
    function onUp() {
      handleEl.classList.remove("active");
      document.body.classList.remove("is-resizing-layout");
      if (onEnd) onEnd();
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("blur", onUp);
    }
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("blur", onUp);
  });
  if (onReset) {
    handleEl.addEventListener("dblclick", (e) => {
      e.preventDefault();
      onReset();
    });
  }
}

function initLayoutResizers() {
  // Restore persisted layout dimensions
  if (typeof localStorage !== "undefined") {
    const savedSidebarW = localStorage.getItem("lecturemind_sidebar_w");
    if (savedSidebarW) document.documentElement.style.setProperty("--sidebar-w", savedSidebarW);

    const savedSplit = localStorage.getItem("lecturemind_workspace_split");
    if (savedSplit) document.documentElement.style.setProperty("--split-left", savedSplit);

    const savedNotesW = localStorage.getItem("lecturemind_notes_width") || "100%";
    applyNotesWidth(savedNotesW, false);
  }

  // 1. Sidebar right-edge stretch handle
  const sidebar = document.getElementById("sidebar");
  const sidebarHandle = document.getElementById("sidebar-resize-handle");
  let startSidebarW = 252;
  attachDragResize({
    handleEl: sidebarHandle,
    onStart: () => {
      if (sidebar) {
        sidebar.classList.add("is-resizing");
        startSidebarW = sidebar.getBoundingClientRect().width;
      }
    },
    onDrag: (clientX, startX) => {
      const clamped = Math.max(200, Math.min(440, Math.round(startSidebarW + (clientX - startX))));
      document.documentElement.style.setProperty("--sidebar-w", `${clamped}px`);
    },
    onEnd: () => {
      if (sidebar) sidebar.classList.remove("is-resizing");
      const val = getComputedStyle(document.documentElement).getPropertyValue("--sidebar-w").trim();
      if (val && typeof localStorage !== "undefined") localStorage.setItem("lecturemind_sidebar_w", val);
    },
    onReset: () => {
      document.documentElement.style.setProperty("--sidebar-w", "252px");
      if (typeof localStorage !== "undefined") localStorage.removeItem("lecturemind_sidebar_w");
    },
  });

  // 2. Dual-pane Video <-> Tutor Chat splitter handle
  const workspaceEl = document.getElementById("study-workspace");
  const splitHandle = document.getElementById("workspace-split-handle");
  let wsRect = null;
  attachDragResize({
    handleEl: splitHandle,
    onStart: () => {
      wsRect = workspaceEl ? workspaceEl.getBoundingClientRect() : null;
    },
    onDrag: (clientX) => {
      if (!wsRect || wsRect.width <= 0) return;
      const pct = ((clientX - wsRect.left) / wsRect.width) * 100;
      const clamped = Math.max(30, Math.min(68, Math.round(pct * 10) / 10));
      document.documentElement.style.setProperty("--split-left", `${clamped}%`);
    },
    onEnd: () => {
      const val = getComputedStyle(document.documentElement).getPropertyValue("--split-left").trim();
      if (val && typeof localStorage !== "undefined") localStorage.setItem("lecturemind_workspace_split", val);
    },
    onReset: () => {
      document.documentElement.style.setProperty("--split-left", "52%");
      if (typeof localStorage !== "undefined") localStorage.removeItem("lecturemind_workspace_split");
    },
  });

  // 3. Smart Notes sheet edge stretch handles (left & right symmetric resize)
  const notesSheet = document.getElementById("notes-output");
  const notesLeftHandle = document.getElementById("notes-resize-left");
  const notesRightHandle = document.getElementById("notes-resize-right");
  let startNotesW = 1000;
  let notesParentW = 1200;

  function makeNotesEdgeConfig(handleEl, direction) {
    return {
      handleEl,
      onStart: () => {
        if (notesSheet) {
          startNotesW = notesSheet.getBoundingClientRect().width;
          notesParentW = notesSheet.parentElement ? notesSheet.parentElement.getBoundingClientRect().width - 36 : 1400;
        }
      },
      onDrag: (clientX, startX) => {
        const delta = (clientX - startX) * direction * 2;
        const maxAllowed = Math.max(760, notesParentW);
        const clamped = Math.max(640, Math.min(maxAllowed, Math.round(startNotesW + delta)));
        applyNotesWidth(clamped >= maxAllowed - 12 ? "100%" : `${clamped}px`, false);
      },
      onEnd: () => {
        const val = getComputedStyle(document.documentElement).getPropertyValue("--notes-max-w").trim();
        if (val && typeof localStorage !== "undefined") localStorage.setItem("lecturemind_notes_width", val);
      },
      onReset: () => applyNotesWidth("100%", true),
    };
  }
  attachDragResize(makeNotesEdgeConfig(notesLeftHandle, -1));
  attachDragResize(makeNotesEdgeConfig(notesRightHandle, 1));

  // 4. Auto-expand Tutor Chat input box gently while typing
  const chatInput = document.getElementById("chat-textarea");
  if (chatInput) {
    chatInput.addEventListener("input", () => {
      chatInput.style.height = "auto";
      chatInput.style.height = `${Math.min(180, Math.max(24, chatInput.scrollHeight))}px`;
    });
  }

  // 5. Chat scroll-to-bottom floating button & Notes reading progress bar
  const chatThread = document.getElementById("chat-messages-container");
  if (chatThread) {
    chatThread.addEventListener("scroll", updateChatScrollButton);
  }
  const notesCanvas = document.getElementById("notes-reading-canvas");
  const notesProgressBar = document.getElementById("notes-reading-progress-bar");
  if (notesCanvas && notesProgressBar) {
    notesCanvas.addEventListener("scroll", () => {
      const scrollable = notesCanvas.scrollHeight - notesCanvas.clientHeight;
      const pct = scrollable > 0 ? Math.min(100, (notesCanvas.scrollTop / scrollable) * 100) : 0;
      notesProgressBar.style.width = `${pct}%`;
    });
  }
}

function scrollSuggestionsNext() {
  const slider = document.getElementById("suggestion-chips-container");
  if (!slider) return;
  if (slider.scrollLeft + slider.clientWidth >= slider.scrollWidth - 8) {
    slider.scrollTo({ left: 0, behavior: "smooth" });
  } else {
    slider.scrollBy({ left: 220, behavior: "smooth" });
  }
}

// ── Command Palette (Ctrl+K / Cmd+K) ───────────────────────────────────────────
let cmdActiveIndex = 0;
let cmdItems = [];

function openCommandPalette() {
  const modal = document.getElementById("command-palette-modal");
  const input = document.getElementById("cmd-palette-input");
  if (!modal || !input) return;
  modal.classList.remove("hidden");
  input.value = "";
  cmdActiveIndex = 0;
  renderCommandPaletteItems("");
  setTimeout(() => input.focus(), 20);
}

function closeCommandPalette() {
  const modal = document.getElementById("command-palette-modal");
  if (modal) modal.classList.add("hidden");
}

function renderCommandPaletteItems(query) {
  const list = document.getElementById("cmd-palette-list");
  if (!list) return;
  const q = (query || "").toLowerCase().trim();

  const actions = [
    { group: "Actions", title: "New Lecture", sub: "Paste YouTube URL", run: () => openNewVideoModal() },
    { group: "Actions", title: document.body.classList.contains("theme-light") ? "Switch to Dark Mode" : "Switch to Light Mode", sub: "Theme", run: () => toggleTheme() },
  ];
  if (currentVideoId) {
    actions.push(
      { group: "Workspace", title: "Open Tutor Chat", sub: "Q&A", run: () => switchMainTab("chat") },
      { group: "Workspace", title: "Open Smart Notes", sub: "Study Guide", run: () => switchMainTab("notes") },
      { group: "Workspace", title: "Open Practice Quiz", sub: "Test", run: () => switchMainTab("quiz") },
      { group: "Workspace", title: "Open Full Transcript", sub: "Reader", run: () => switchMainTab("transcript") },
      { group: "Notes", title: "Set Notes Width: Compact (760px)", sub: "Notes", run: () => { switchMainTab("notes"); setNotesWidthPreset("760px"); } },
      { group: "Notes", title: "Set Notes Width: Wide (1160px)", sub: "Notes", run: () => { switchMainTab("notes"); setNotesWidthPreset("1160px"); } },
      { group: "Notes", title: "Set Notes Width: Full", sub: "Notes", run: () => { switchMainTab("notes"); setNotesWidthPreset("100%"); } }
    );
    if (currentNotesContent) {
      actions.push(
        { group: "Export", title: "Download Notes as PDF (.pdf)", sub: "Export", run: () => downloadNotes("pdf") },
        { group: "Export", title: "Download Notes as Word (.docx)", sub: "Export", run: () => downloadNotes("docx") },
        { group: "Export", title: "Download Notes as Markdown (.md)", sub: "Export", run: () => downloadNotes("md") }
      );
    }
  }
  const lectureItems = cachedLibraryVideos.map(v => ({
    group: "Library",
    title: v.title || "Untitled Lecture",
    sub: `${v.chunk_count} sections`,
    run: () => loadVideoFromLibrary(v.video_id, v.youtube_video_id, v.title, v.chunk_count),
  }));

  const all = [...actions, ...lectureItems].filter(item =>
    !q || item.title.toLowerCase().includes(q) || item.group.toLowerCase().includes(q) || item.sub.toLowerCase().includes(q)
  );
  cmdItems = all;
  if (cmdActiveIndex >= cmdItems.length) cmdActiveIndex = 0;

  if (cmdItems.length === 0) {
    list.innerHTML = `<div class="transcript-loading-state">No matching commands or lectures</div>`;
    return;
  }

  let html = "";
  let lastGroup = "";
  cmdItems.forEach((item, idx) => {
    if (item.group !== lastGroup) {
      html += `<div class="cmd-section-label">${escapeHtml(item.group)}</div>`;
      lastGroup = item.group;
    }
    html += `<button type="button" class="cmd-item ${idx === cmdActiveIndex ? "active" : ""}" data-cmd-idx="${idx}">
      <span>${escapeHtml(item.title)}</span>
      <span class="cmd-item-sub">${escapeHtml(item.sub)}</span>
    </button>`;
  });
  list.innerHTML = html;
  list.querySelectorAll(".cmd-item").forEach(btn => {
    btn.addEventListener("click", () => {
      const i = parseInt(btn.dataset.cmdIdx, 10);
      if (cmdItems[i]) {
        closeCommandPalette();
        cmdItems[i].run();
      }
    });
  });
}

function handleCommandPaletteKey(e) {
  if (e.key === "Escape") {
    closeCommandPalette();
    return;
  }
  if (e.key === "ArrowDown") {
    e.preventDefault();
    if (cmdItems.length) {
      cmdActiveIndex = (cmdActiveIndex + 1) % cmdItems.length;
      renderCommandPaletteItems(e.target.value);
    }
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    if (cmdItems.length) {
      cmdActiveIndex = (cmdActiveIndex - 1 + cmdItems.length) % cmdItems.length;
      renderCommandPaletteItems(e.target.value);
    }
  } else if (e.key === "Enter") {
    e.preventDefault();
    if (cmdItems[cmdActiveIndex]) {
      const target = cmdItems[cmdActiveIndex];
      closeCommandPalette();
      target.run();
    }
  }
}

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    const modal = document.getElementById("command-palette-modal");
    if (modal && !modal.classList.contains("hidden")) closeCommandPalette();
    else openCommandPalette();
  } else if (e.key === "Escape") {
    closeCommandPalette();
  }
});

// Global initialization
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initLayoutResizers();
  // Always display the main page by default when entering the website
  switchMainView("onboarding");
  // Initialize Auth state & load user library
  initAuthSession();
  const heroInput = document.getElementById("youtube-url-input");
  if (heroInput) {
    heroInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") handleProcessVideo();
    });
  }
});




