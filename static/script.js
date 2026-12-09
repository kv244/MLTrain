// script.js — Connect 4 frontend: board rendering, AI move/hint/rating requests, audio, and modals.

// Game State
const ROWS = 6;
const COLS = 7;
let board = [];
let boardHistory = []; // Step 5: Undo stack
let currentPlayer = 1; // 1 = Human, -1 = AI (default if AI plays first)
let humanPlayer = 1;
let gameOver = false;
let moveCount = 0; // Track total moves
let moveSequence = []; // Ordered list of column plays for trajectory logging

// Session metadata (populated by initWelcomeMessage after geo-IP resolves)
let sessionCountry = "";

// LocalStorage Persistence
let stats = JSON.parse(localStorage.getItem("c4_stats")) || { games: 0, player: 0, ai: 0 };

function updateStatsUI() {
    document.getElementById('statGames').innerText = stats.games;
    document.getElementById('statPlayerWins').innerText = stats.player;
    document.getElementById('statAiWins').innerText = stats.ai;
}

const CHIP_STYLES = [
    'chip-style-circuit',
    'chip-style-scanner',
    'chip-style-cross',
    'chip-style-hex',
    'chip-style-diamond',
    'chip-style-pulse',
];

const DIFF_DESC = {
    easy:   'Easy — AI plays mostly random moves. Hints shown automatically. Great for beginners.',
    medium: 'Medium — AI mixes strategy with random moves. A fair challenge.',
    hard:   'Hard — full AlphaZero AI. Expect a draw at best; winning is very unlikely.'
};

let _hintAbortController = null;
let _hintTimerId = null;

// Move ratings run in the background. The token is bumped on every new game,
// human move and undo, so a rating that arrives late for an older position is dropped.
let _assessToken = 0;

// ── Server-side cancellation ──
// Every search request is tagged with this page's random id and a per-kind epoch.
// The server drops requests that a newer one (or an explicit cancel) has superseded,
// and stops a running search early instead of finishing work nobody will read.
const _clientId = (window.crypto && crypto.randomUUID)
    ? crypto.randomUUID()
    : (Math.random().toString(36).slice(2) + Date.now().toString(36) + '-client');
const _epoch = { move: 0, hint: 0, assess: 0 };
let _gameGen = 0;   // bumped when a game starts; a late AI reply for an older game is ignored

function cancelServerWork(kinds) {
    const upto = {};
    kinds.forEach(k => { upto[k] = _epoch[k]; });
    try {
        fetch('/api/cancel', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ client_id: _clientId, upto }),
            keepalive: true
        }).catch(() => {});
    } catch (e) { /* best effort */ }
}
// A star rating only needs a rough visit-count ratio, not full playing strength,
// so it is capped well below the Think Intensity slider.
const ASSESS_MAX_SIMS = 200;

function ratingsEnabled() {
    const el = document.getElementById('ratingsToggle');
    return !el || el.checked;
}

function getSimCount() {
    const v = parseInt(document.getElementById('simsSlider').value);
    return isNaN(v) ? 400 : v;
}

// DOM Elements
const _board = document.getElementById('c4Board');
const _modelSelect = document.getElementById('modelSelect');
const _difficultySelect = document.getElementById('difficultySelect');
const _badge = document.getElementById('turnBadge');
const _boardArea = document.getElementById('boardArea');
const _btnReset = document.getElementById('btnReset');
const _btnAudio = document.getElementById('btnToggleAudio');
const _btnHint = document.getElementById('btnHint');
const _btnUndo = document.getElementById('btnUndo');
const _heatmapLayer = document.getElementById('heatmapLayer');

// Init
document.addEventListener("DOMContentLoaded", () => {
    updateStatsUI();
    loadModels();
    
    // Audio Toggle
    if (_btnAudio) {
        _btnAudio.addEventListener('click', () => {
            const isPlaying = AudioEngine.toggle();
            syncAudioUI(isPlaying);
        });
    }

    // Welcome Message (Geo-IP)
    initWelcomeMessage();

    // Difficulty description
    const _diffHint = document.getElementById('difficultyHint');
    function updateDiffHint() {
        if (_diffHint) _diffHint.innerText = DIFF_DESC[_difficultySelect.value] || '';
    }
    _difficultySelect.addEventListener('change', updateDiffHint);
    updateDiffHint();

    // Think Intensity slider label
    const _simsSlider = document.getElementById('simsSlider');
    const _simsLabel = document.getElementById('simsLabel');
    if (_simsSlider && _simsLabel) {
        _simsSlider.addEventListener('input', () => {
            _simsLabel.innerText = _simsSlider.value;
        });
    }

    // Move ratings on/off (remembered between visits)
    const _ratingsToggle = document.getElementById('ratingsToggle');
    if (_ratingsToggle) {
        _ratingsToggle.checked = localStorage.getItem('c4_ratings') !== 'off';
        _ratingsToggle.addEventListener('change', () => {
            localStorage.setItem('c4_ratings', _ratingsToggle.checked ? 'on' : 'off');
            if (!_ratingsToggle.checked) {
                _assessToken++;      // discard any rating still in flight
                cancelServerWork(['assess']);
                clearAssessment();
            }
        });
    }

    // Step 4: Hint button
    if (_btnHint) {
        _btnHint.addEventListener('click', () => getHint());
    }

    // Step 5: Undo button
    if (_btnUndo) {
        _btnUndo.addEventListener('click', () => undoMove());
    }

    // Facebook share
    const _fbBtn = document.getElementById('fb-share-btn');
    if (_fbBtn) {
        _fbBtn.addEventListener('click', () => {
            window.open(
                'https://www.facebook.com/sharer/sharer.php?u=https%3A%2F%2Fc4star.com',
                'fb-share',
                'width=600,height=500,resizable=yes,scrollbars=yes'
            );
        });
    }

    // Start controls
    document.getElementById('btnPlayerFirst').addEventListener('click', () => startGame(1));
    document.getElementById('btnAiFirst').addEventListener('click', () => startGame(-1));
    _btnReset.addEventListener('click', () => startGame(humanPlayer));
});

async function loadModels() {
    try {
        const res = await fetch('/api/models');
        const data = await res.json();
        
        _modelSelect.innerHTML = '';
        if (data.models.length === 0) {
            _modelSelect.innerHTML = '<option value="">No models found (.onnx)</option>';
            return;
        }

        data.models.forEach(model => {
            const opt = document.createElement('option');
            opt.value = model;
            opt.innerText = model;
            _modelSelect.appendChild(opt);
        });
        
        // Fetch hardware info
        fetch('/api/info')
            .then(r => r.json())
            .then(info => {
                document.getElementById('hardwareBadge').innerText = info.device;
            })
            .catch(e => console.error("Info error:", e));
    } catch (e) {
        console.error("Failed to fetch models", e);
        _modelSelect.innerHTML = '<option value="">Server Error</option>';
    }
}

function initBoard() {
    _board.innerHTML = '';
    board = Array(ROWS).fill(0).map(() => Array(COLS).fill(0));
    boardHistory = []; // Clear history
    updateActionButtons();
    hideHeatmap();

    for (let c = 0; c < COLS; c++) {
        const colDiv = document.createElement('div');
        colDiv.classList.add('column');
        colDiv.dataset.col = c;
        colDiv.addEventListener('click', () => handleColumnClick(c));

        // We append from r=ROWS-1 down to 0. 
        // With column-reverse in CSS, this places r=5 (the bottom row in Python) at the visual bottom.
        for (let r = ROWS - 1; r >= 0; r--) {
            const spot = document.createElement('div');
            spot.classList.add('spot');
            spot.id = `spot-${r}-${c}`;
            colDiv.appendChild(spot);
        }
        _board.appendChild(colDiv);
    }
}

function startGame(human_role) {
    if (!_modelSelect.value) {
        alert("Please wait for models to load or ensure .onnx files exist.");
        return;
    }

    humanPlayer = human_role;
    currentPlayer = 1; // 1 always goes first in Connect4
    gameOver = false;
    moveCount = 0;
    moveSequence = [];
    _assessToken++;   // drop any rating still in flight from the previous game
    _gameGen++;       // ignore a late AI reply that belongs to the previous game
    cancelServerWork(['move', 'hint', 'assess']);

    initBoard();

    // Pick a random inner-ring style for this game
    _board.classList.remove(...CHIP_STYLES);
    _board.classList.add(CHIP_STYLES[Math.floor(Math.random() * CHIP_STYLES.length)]);

    clearAssessment();
    const _gameSummaryCont = document.getElementById('gameSummaryContainer');
    if (_gameSummaryCont) _gameSummaryCont.innerHTML = '';
    WinEffects.reset();
    
    _boardArea.classList.remove('hidden');
    // On phones the settings panel fills the first screen, so the board is created
    // below the fold and nothing seems to happen. Scroll it into view.
    _boardArea.scrollIntoView({ behavior: 'smooth', block: 'start' });
    _btnReset.classList.add('hidden');
    _board.classList.remove('disabled');
    _difficultySelect.disabled = true;
    const _simsSliderEl = document.getElementById('simsSlider');
    if (_simsSliderEl) _simsSliderEl.disabled = true;
    const kofi = document.getElementById('kofi-container');
    if (kofi) kofi.style.display = 'none';

    
    updateTurnUI();

    // Start music if not already playing (User gesture context from click)
    if (typeof AudioEngine !== 'undefined' && !AudioEngine.isPlaying) {
        const isPlaying = AudioEngine.toggle();
        syncAudioUI(isPlaying);
        
        // Auto-stop after 10 seconds
        setTimeout(() => {
            if (AudioEngine.isPlaying) {
                AudioEngine.toggle();
                syncAudioUI(false);
            }
        }, 10000);
    }

    // If AI is player 1, trigger AI move immediately
    if (humanPlayer !== currentPlayer) {
        triggerAiMove();
    }
}

async function handleColumnClick(c) {
    if (gameOver || currentPlayer !== humanPlayer) return;

    // Check if row 0 (top) is empty
    if (board[0][c] !== 0) return;

    // Cancel the pending auto-hint timer (prevents stale hint from firing mid-assessment)
    if (_hintTimerId !== null) {
        clearTimeout(_hintTimerId);
        _hintTimerId = null;
    }
    // Cancel any in-flight hint request so it doesn't queue behind the AI move
    if (_hintAbortController) {
        _hintAbortController.abort();
        _hintAbortController = null;
    }
    clearBestMoveHint();

    // Save history BEFORE move
    saveHistory();

    // Disable board immediately during processing
    _board.classList.add('disabled');
    hideHeatmap();

    // Stop the previous rating/hint on the server: the AI's search is about to start.
    cancelServerWork(['hint', 'assess']);
    // PRE-MOVE: Save state for assessment
    const boardBefore = JSON.parse(JSON.stringify(board));

    // Play move visually and internally
    const r = getLowestEmptyRow(c);
    if (r === -1) {
        _board.classList.remove('disabled');
        return;
    }

    playMove(r, c, humanPlayer);

    // Rate the move in the background. This used to be awaited here, so every
    // human move paid for a second full MCTS search (plus a possible Gemini call)
    // before the AI had even started thinking.
    const token = ++_assessToken;
    const rateThisMove = () => {
        if (ratingsEnabled()) fetchAssessment(boardBefore, c, humanPlayer, token);
    };

    const winningLine = checkWinResult(r, c, humanPlayer);
    if (winningLine) {
        endGame("You Win!", winningLine);
        rateThisMove();
        return;
    } else if (isDraw()) {
        endGame("It's a Draw!");
        rateThisMove();
        return;
    }

    currentPlayer *= -1;
    updateTurnUI();
    await triggerAiMove();
    // Sent only after the AI has replied, so the server is free while the human thinks
    // and the rating never sits in front of the AI's search on the single worker.
    rateThisMove();
}

async function fetchAssessment(prevBoard, move, movingPlayer, token) {
    const sims = Math.min(getSimCount(), ASSESS_MAX_SIMS);
    if (!sims) return null;

    const epoch = ++_epoch.assess;
    try {
        const res = await fetch('/api/assess', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                model: _modelSelect.value,
                board: prevBoard,
                move: move,
                current_player: movingPlayer, 
                simulations: sims,
                client_id: _clientId,
                epoch: epoch
            })
        });

        if (!res.ok) {
            const errData = await res.json().catch(() => ({}));
            console.error("Assessment API error:", res.status, errData);
            return null;
        }

        const data = await res.json();
        if (data.stale) return null;   // the server abandoned it: a newer request replaced it
        // Drop the rating if the game restarted, the move was undone or the human has moved again.
        if (token !== _assessToken) return data;
        if (data.score) {
            showAssessment(data);
        }
        return data;
    } catch (e) {
        console.error("Assessment failed due to network error", e);
        return null;
    }
}

function showAssessment(data) {
    const container = document.getElementById('assessmentContainer');
    
    // Create fragment for better perf
    const badge = document.createElement('div');
    badge.className = 'assessment-badge';
    
    const starsDiv = document.createElement('div');
    starsDiv.className = 'stars';
    
    for (let i = 0; i < data.score; i++) {
        const s = document.createElement('span');
        s.className = 'star-filled';
        s.textContent = '★';
        s.style.animationDelay = `${i * 0.15}s`;
        starsDiv.appendChild(s);
    }
    for (let i = 0; i < (5 - data.score); i++) {
        const s = document.createElement('span');
        s.className = 'star-empty';
        s.textContent = '☆';
        starsDiv.appendChild(s);
    }
    
    const commentDiv = document.createElement('div');
    commentDiv.className = 'comment-text';
    commentDiv.textContent = data.comment; 
    
    badge.appendChild(starsDiv);
    badge.appendChild(commentDiv);
    
    if (data.ai_quote) {
        const quoteDiv = document.createElement('div');
        quoteDiv.className = 'ai-quote';
        quoteDiv.textContent = data.ai_quote;
        badge.appendChild(quoteDiv);
    }
    
    container.innerHTML = '';
    container.appendChild(badge);
    
    if (typeof AudioEngine !== 'undefined') {
        if (AudioEngine.isPlaying) AudioEngine.setIntensity(data.score);
        // Menace sting fires as a standalone effect regardless of background music state
        if (data.score <= 2) AudioEngine.playMenace();
    }

    clearBestMoveHint();
    if (data.score <= 2) {
        const bestCol = document.querySelector(`.column[data-col="${data.best_move}"]`);
        if (bestCol) bestCol.classList.add('best-move-hint');
    }
}

function syncAudioUI(isPlaying) {
    if (!_btnAudio) return;
    if (isPlaying) {
        _btnAudio.classList.add('active');
        _btnAudio.innerHTML = '<span class="icon">🔊</span> Soundtrack: ON';
    } else {
        _btnAudio.classList.remove('active');
        _btnAudio.innerHTML = '<span class="icon">♪</span> Soundtrack: OFF';
    }
}

function clearAssessment() {
    document.getElementById('assessmentContainer').innerHTML = '';
    clearBestMoveHint();
}

// Show a brief note about the AI's weakest move after the human wins.
// Called asynchronously once /api/game_summary responds.
function showGameSummary(data) {
    const container = document.getElementById('gameSummaryContainer');
    if (!container) return;
    // Server returns {"blunder": null} when all AI moves were forced tactical overrides.
    // Server returns {"blunder_ply": N, ...} when a blunder was found.
    // blunder_ply == null covers both the explicit null-blunder response and network errors.
    if (!data || data.blunder_ply == null) {
        container.innerHTML = '';
        return;
    }
    // quality_ratio: 1.0 = optimal, 0.0 = completely wrong column
    const pctOff = Math.round((1 - data.quality_ratio) * 100);
    let msg;
    if (data.better_col !== data.blunder_col) {
        msg = `AI's toughest moment: move ${data.blunder_ply + 1} · played col ${data.blunder_col + 1}, optimal was col ${data.better_col + 1} (${pctOff}% off)`;
    } else {
        msg = `AI played optimally throughout — no clear blunder found`;
    }
    const el = document.createElement('div');
    el.className = 'game-summary-blunder';
    el.textContent = msg;
    container.innerHTML = '';
    container.appendChild(el);
}

function clearBestMoveHint() {
    document.querySelectorAll('.column').forEach(c => c.classList.remove('best-move-hint'));
}

function getLowestEmptyRow(c) {
    for (let r = ROWS - 1; r >= 0; r--) {
        if (board[r][c] === 0) return r;
    }
    return -1;
}

// v1.8.0 — 2026-04-11
// playMove: added chip-fresh class (triggers CSS drop-in + sizzle animations
// defined in style.css) and calls spawnSparks() for particle burst on placement.
// chip-fresh is removed after 800 ms so the settled breathing-glow animation
// can take over without an explicit JS animation loop.
function playMove(r, c, player) {
    // Pass row so audio pitch/weight scales with drop depth (row 0=top, 5=bottom)
    if (typeof AudioEngine !== 'undefined') AudioEngine.playSwoosh(r);
    createStardustTrail(c, r, player);

    board[r][c] = player;
    moveCount++;
    moveSequence.push(c);

    document.querySelectorAll('.latest-piece').forEach(el => el.classList.remove('latest-piece'));

    const spot = document.getElementById(`spot-${r}-${c}`);
    if (player === 1) spot.classList.add('chip-1');
    else if (player === -1) spot.classList.add('chip-2');

    // Random bounce heights so each drop lands slightly differently
    spot.style.setProperty('--bounce-h1', `-${(5 + Math.random() * 8).toFixed(1)}px`);
    spot.style.setProperty('--bounce-h2', `-${(1 + Math.random() * 4).toFixed(1)}px`);

    // Random ring spin speed: 2.5–5.5 s per rotation so each piece has its own pace
    const ringSpeed = (2.5 + Math.random() * 3.0).toFixed(2) + 's';
    spot.style.setProperty('--ring-speed', ringSpeed);

    // 15 % chance of a "charged" electric flash on placement
    const isCharged = Math.random() < 0.15;
    spot.classList.add('latest-piece', isCharged ? 'chip-charged' : 'chip-fresh');
    spawnSparks(spot, player);
    setTimeout(() => spot.classList.remove('chip-fresh', 'chip-charged'), 800);
}

// v1.8.0 — 2026-04-11
// spawnSparks: .spot has overflow:hidden so pseudo-element sparks would be
// clipped. Instead we use getBoundingClientRect() to get the viewport centre
// of the spot, then append position:fixed <div class="spark"> elements directly
// to <body>. Each spark uses a CSS custom property --angle so the single
// @keyframes spark-fly rule handles all 8 directions.
function spawnSparks(spot, player) {
    const rect  = spot.getBoundingClientRect();
    const cx    = rect.left + rect.width  / 2;
    const cy    = rect.top  + rect.height / 2;
    const color = player === 1 ? '#ff2d55' : '#ffe700';
    const count = 8;
    for (let i = 0; i < count; i++) {
        const spark = document.createElement('div');
        spark.className = 'spark';
        spark.style.left = cx + 'px';
        spark.style.top  = cy + 'px';
        const angle = (360 / count) * i + (Math.random() * 22 - 11);
        spark.style.setProperty('--angle', `${angle}deg`);
        spark.style.background = color;
        spark.style.boxShadow  = `0 0 4px 1px ${color}`;
        document.body.appendChild(spark);
        setTimeout(() => spark.remove(), 620);
    }
}

function createStardustTrail(col, endRow, player) {
    const colEl = document.querySelector(`.column[data-col="${col}"]`);
    if (!colEl) return;

    // Ensure relative positioning for tracking
    colEl.style.position = 'relative';

    const colHeight = colEl.clientHeight;
    const endY = ((endRow + 0.5) / ROWS) * colHeight;

    const particleCount = 10;
    const duration = 400;

    for (let i = 0; i < particleCount; i++) {
        setTimeout(() => {
            const p = document.createElement('div');
            p.className = 'stardust-particle';
            p.style.cssText = `left: 50%; top: 0;`;
            
            colEl.appendChild(p);
            
            p.animate([
                { transform: 'translate(-50%, 0) scale(1)', opacity: 0.8 },
                { transform: `translate(-50%, ${endY}px) scale(1)`, opacity: 0.6, offset: 0.7 },
                { transform: `translate(calc(-50% + ${Math.random()*40-20}px), ${endY + 20}px) scale(0)`, opacity: 0 }
            ], {
                duration: 600,
                easing: 'cubic-bezier(0.25, 0.46, 0.45, 0.94)',
                fill: 'forwards'
            });

            setTimeout(() => p.remove(), 800);
        }, (i * (duration / particleCount)));
    }
}

// Step 4: Hint function
// Auto-hints (easy mode) run on every turn, so they use a light search; the Get Hint
// button still uses the full Think Intensity.
const AUTO_HINT_SIMS = 50;

async function getHint(auto = false) {
    if (gameOver || currentPlayer !== humanPlayer) return;

    if (_hintAbortController) _hintAbortController.abort();
    _hintAbortController = new AbortController();

    _btnHint.disabled = true;
    _btnHint.innerText = "Thinking...";
    const epoch = ++_epoch.hint;

    try {
        const res = await fetch('/api/move', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            signal: _hintAbortController.signal,
            body: JSON.stringify({
                model: _modelSelect.value,
                board: board,
                current_player: humanPlayer,
                simulations: auto ? Math.min(getSimCount(), AUTO_HINT_SIMS) : getSimCount(),
                difficulty: 'hard',  // hints always use the strongest play
                client_id: _clientId,
                kind: 'hint',
                epoch: epoch
            })
        });
        
        if (!res.ok) throw new Error(await apiErrorDetail(res));
        
        const data = await res.json();
        if (data.stale) return;   // superseded by a newer hint or a move
        const bestColIdx = data.move;
        
        // Visual Hint
        clearBestMoveHint();
        const colEl = document.querySelector(`.column[data-col="${bestColIdx}"]`);
        if (colEl) {
            colEl.classList.add('best-move-hint');
            // Remove after 3s
            setTimeout(() => colEl.classList.remove('best-move-hint'), 3000);
        }
    } catch (e) {
        if (e.name !== 'AbortError') {
            console.error("Hint failed", e);
            if (!auto) alert("Hint could not be fetched.\n" + e.message);
        }
    } finally {
        _hintAbortController = null;
        _btnHint.disabled = false;
        _btnHint.innerText = "Get Hint";
    }
}

// Step 5: Undo Move
function saveHistory() {
    boardHistory.push(JSON.parse(JSON.stringify(board)));
}

function undoMove() {
    if (boardHistory.length < 2 || gameOver || currentPlayer !== humanPlayer) return;

    // Pop the state from BEFORE AI's move AND the state from BEFORE player's move
    boardHistory.pop(); // AI state
    const previousState = boardHistory.pop();
    _assessToken++;     // the rated move no longer exists
    cancelServerWork(['hint', 'assess']);

    board = previousState;
    moveCount = Math.max(0, moveCount - 2); // Undo both player and AI move
    moveSequence.splice(moveCount); // Keep in sync with moveCount
    renderBoard();
    clearAssessment();
    hideHeatmap();
    updateActionButtons();
}

function renderBoard() {
    // Clear latest move highlight on full render/undo
    document.querySelectorAll('.latest-piece').forEach(el => el.classList.remove('latest-piece'));

    for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
            const spot = document.getElementById(`spot-${r}-${c}`);
            spot.className = 'spot'; // Reset
            if (board[r][c] === 1) spot.classList.add('chip-1');
            else if (board[r][c] === -1) spot.classList.add('chip-2');
        }
    }
}

async function triggerAiMove() {
    const difficulty = _difficultySelect.value;
    const sims = getSimCount();
    const gen = _gameGen;
    const epoch = ++_epoch.move;

    _board.classList.add('disabled');
    updateActionButtons();

    try {
        const payload = {
            model: _modelSelect.value,
            board: board,
            current_player: currentPlayer,
            simulations: sims,
            difficulty: difficulty,
            client_id: _clientId,
            kind: 'move',
            epoch: epoch
        };

        const res = await fetch('/api/move', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload),
            signal: AbortSignal.timeout(90000)  // 90-second watchdog — prevents permanent "AI is thinking" hang
        });

        if (gen !== _gameGen) return;   // a new game started while the AI was thinking

        if (!res.ok) {
            const detail = await apiErrorDetail(res);
            console.error("Move API error:", detail);
            alert("The AI could not move.\n" + detail);
            endGame(`Error ${res.status}`);
            return;
        }

        const data = await res.json();
        if (gen !== _gameGen || data.stale) return;

        if (data.error) {
            alert("AI Error: " + data.error);
            endGame("System Error");
            return;
        }

        const col = data.move;
        if (col === null || col === undefined || col < 0 || col >= 7) {
            console.error("AI returned invalid move", data);
            endGame("AI Error");
            return;
        }
        const row = getLowestEmptyRow(col);
        if (row === -1) {
            console.error("AI tried to play in full column", col);
            endGame("AI Error");
            return;
        }

        // Step 3: Show heatmap; trigger menace if AI is highly confident
        if (data.probs) {
            showHeatmap(data.probs);
            if (typeof AudioEngine !== 'undefined' && Math.max(...data.probs) > 0.65) {
                AudioEngine.playMenace();
            }
        }

        playMove(row, col, currentPlayer);

        // Step 1.4: Use server-provided winning cells
        if (data.winning_cells && data.winning_cells.length > 0) {
            endGame("AI Wins!", data.winning_cells);
            return;
        }

        const winningLine = checkWinResult(row, col, currentPlayer);
        if (winningLine) {
            endGame("AI Wins!", winningLine);
            return;
        } else if (isDraw()) {
            endGame("It's a Draw!");
            return;
        }

        currentPlayer *= -1;
        updateTurnUI();
        _board.classList.remove('disabled');
        updateActionButtons();

    } catch (e) {
        if (gen !== _gameGen) return;
        console.error("Network error fetching AI move", e);
        endGame("Connection Lost");
    }
}

// Step 3: Heatmap logic
function showHeatmap(probs) {
    _heatmapLayer.classList.remove('hidden');
    probs.forEach((p, i) => {
        const bar = document.getElementById(`bar-${i}`);
        if (bar) {
            bar.style.transform = `scaleY(${p * 2.5})`; // Scale for visibility
            bar.style.opacity = Math.max(0.1, p);
        }
    });
}

function hideHeatmap() {
    _heatmapLayer.classList.add('hidden');
}

function checkWinResult(r, c, player) {
    const directions = [[0, 1], [1, 0], [1, 1], [1, -1]];
    for (let [dr, dc] of directions) {
        let line = [[r, c]];
        for (let sign of [1, -1]) {
            let nr = r + dr * sign;
            let nc = c + dc * sign;
            while (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS && board[nr][nc] === player) {
                line.push([nr, nc]);
                nr += dr * sign;
                nc += dc * sign;
            }
        }
        if (line.length >= 4) return line;
    }
    return null;
}

function isDraw() {
    for (let c = 0; c < COLS; c++) {
        if (board[0][c] === 0) return false;
    }
    return true;
}

function updateTurnUI() {
    if (gameOver) return;

    if (currentPlayer === humanPlayer) {
        _badge.innerText = "Your Turn";
        _badge.className = "player-turn-badge turn-p1";
        document.documentElement.style.setProperty('--ui-glow', 'var(--neon-magenta)');

        // Auto-hint on easy difficulty
        if (_difficultySelect.value === 'easy') {
            _hintTimerId = setTimeout(() => {
                _hintTimerId = null;
                if (!gameOver && currentPlayer === humanPlayer) getHint(true);
            }, 500);
        }
    } else {
        _badge.innerText = "AI is thinking...";
        _badge.className = "player-turn-badge turn-ai";
        document.documentElement.style.setProperty('--ui-glow', 'var(--neon-cyan)');
    }
}

function updateActionButtons() {
    if (_btnHint) _btnHint.disabled = gameOver || currentPlayer !== humanPlayer;
    if (_btnUndo) _btnUndo.disabled = gameOver || currentPlayer !== humanPlayer || boardHistory.length < 2;
}

// Turn a failed fetch Response into a readable message that includes the server's
// error details (e.g. the rate limit that was hit), so the player can see why.
async function apiErrorDetail(res) {
    let body = {};
    try { body = await res.json(); } catch (_) { /* no JSON body */ }
    const detail = body.description || body.error || body.message || res.statusText || "";
    const advice = res.status === 429
        ? " Too many requests from this connection. Wait about a minute, then try again."
        : "";
    return `HTTP ${res.status}${detail ? ": " + detail : ""}.${advice}`;
}

function endGame(message, winningLine = null) {
    gameOver = true;
    _board.classList.add('disabled');
    _difficultySelect.disabled = false;
    const _simsSliderEnd = document.getElementById('simsSlider');
    if (_simsSliderEnd) _simsSliderEnd.disabled = false;
    updateActionButtons();
    
    _badge.innerText = `${message} in ${moveCount} moves`;
    _badge.className = "player-turn-badge"; 
    
    let winnerId = "draw";
    if (message.includes("You")) {
        _badge.classList.add('turn-p1');
        stats.player++;
        winnerId = "human";
    } else if (message.includes("AI")) {
        _badge.classList.add('turn-p2');
        stats.ai++;
        winnerId = "ai";
    }

    if (winnerId !== "draw" && winningLine) {
        // Step 1.3: Highlight winning cells
        winningLine.forEach(([r, c]) => {
            const spot = document.getElementById(`spot-${r}-${c}`);
            if (spot) spot.classList.add('winning-spot');
        });

        WinEffects.triggerRandom(winnerId, winningLine);

        if (winnerId === "human") {
            setTimeout(() => showWinSaveModal(
                _difficultySelect.value, getSimCount(), moveCount
            ), 1800);
        }

        // Auto-revert effects after 5 seconds but keep the pieces
        setTimeout(() => {
            WinEffects.reset();
            document.querySelectorAll('.winning-spot').forEach(el => el.classList.remove('winning-spot'));
        }, 5000);

        setTimeout(() => {
            _btnReset.classList.remove('hidden');
        }, 1500);
    } else {
        _btnReset.classList.remove('hidden');
    }

    if (winnerId !== "draw" || message.includes("Draw")) {
        stats.games++;
        localStorage.setItem("c4_stats", JSON.stringify(stats));
        updateStatsUI();
        
        fetch('/api/game_end', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                winner:        winnerId,
                model:         _modelSelect.value || "unknown",
                moves:         moveCount,
                country:       sessionCountry,
                difficulty:    _difficultySelect.value,
                move_sequence: moveSequence,
                human_player:  humanPlayer
            })
        }).catch(e => console.error("Telemetry log failed:", e));

        // After a human win, replay the game server-side to find the AI's weakest move.
        // Capture moveCount now so we can discard a stale response if a new game starts.
        if (winnerId === "human" && moveSequence.length >= 7) {
            const summaryMoveCount = moveCount;
            const summarySeq = moveSequence.slice(); // snapshot before it gets reset
            fetch('/api/game_summary', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    model:         _modelSelect.value || "unknown",
                    move_sequence: summarySeq,
                    human_player:  humanPlayer,
                    simulations:   100
                })
            })
            .then(r => r.ok ? r.json() : null)
            .then(data => {
                // Ignore if a new game has started since we fired this request
                if (moveCount !== summaryMoveCount || !gameOver) return;
                showGameSummary(data);
            })
            .catch(e => console.error("Game summary fetch failed:", e));
        }

        const kofi = document.getElementById('kofi-container');
        if (kofi) kofi.style.display = 'flex';

        const fbBtn = document.getElementById('fb-share-btn');
        if (fbBtn) {
            const quote = winnerId === 'human' ? `I just beat an AlphaZero AI at Connect 4 in ${moveCount} moves! Can you do better? 🎮` :
                          winnerId === 'ai'    ? `I lost to an AlphaZero AI in ${moveCount} moves — can you do better? 🤖` :
                                                 `I drew against an AlphaZero AI at Connect 4! 🤝`;
            fbBtn.dataset.quote = quote;
        }
    }
}

function showWinSaveModal(difficulty, simulations, moves) {
    const modal   = document.getElementById('winSaveModal');
    const descEl  = document.getElementById('winModalDesc');
    const nameEl  = document.getElementById('winNameInput');
    const saveBtn = document.getElementById('winSaveBtn');
    const skipBtn = document.getElementById('winSkipBtn');
    const status  = document.getElementById('winSaveStatus');
    if (!modal) return;

    const diffLabel = difficulty.charAt(0).toUpperCase() + difficulty.slice(1);
    descEl.textContent = `You won on level ${diffLabel} / ${simulations} thoughts after ${moves} moves`;
    status.textContent = '';

    const saved = localStorage.getItem('c4_winner_name') || '';
    nameEl.value = saved;

    modal.classList.remove('hidden');
    nameEl.focus();

    const ac = new AbortController();
    const { signal } = ac;

    function close() {
        ac.abort();
        modal.classList.add('hidden');
    }

    skipBtn.addEventListener('click', close, { signal });

    saveBtn.addEventListener('click', async () => {
        const name = nameEl.value.trim();
        if (!name) { nameEl.focus(); return; }

        localStorage.setItem('c4_winner_name', name);
        saveBtn.disabled = true;
        status.style.color = 'var(--neon-cyan)';
        status.textContent = 'Saving…';

        try {
            const res = await fetch('/api/record_win', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, difficulty, simulations, moves })
            });
            if (res.ok) {
                status.style.color = 'var(--neon-lime)';
                status.textContent = `Saved! "${name}" is on the board.`;
                setTimeout(close, 2000);
            } else {
                status.style.color = 'var(--player-1)';
                status.textContent = 'Save failed — try again.';
                saveBtn.disabled = false;
            }
        } catch (_) {
            status.style.color = 'var(--player-1)';
            status.textContent = 'Network error — save failed.';
            saveBtn.disabled = false;
        }
    }, { signal });
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

// Substitute {key} placeholders in a translated template string.
function t(template, vars) {
    return template.replace(/\{(\w+)\}/g, (_, k) => (vars[k] !== undefined ? vars[k] : `{${k}}`));
}

async function initWelcomeMessage() {
    const toast = document.getElementById('welcomeToast');
    const msgEl = document.getElementById('welcomeMessage');
    if (!toast || !msgEl) return;

    toast.classList.remove('hidden');

    // Phase 1: resolve country so we can request the right language.
    let country = "the physical realm";
    try {
        const geoRes = await fetch('https://geolocation-db.com/json/');
        if (geoRes.ok) {
            const geo = await geoRes.json();
            country = geo.country_name || country;
            sessionCountry = geo.country_name || "";
        }
    } catch (_) {}

    // Record session visit in BigQuery (fire-and-forget)
    fetch('/api/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ country: sessionCountry })
    }).catch(() => {});

    // Phase 2: fetch translated strings + dynamic data in parallel.
    const [stringsRes, infoRes, statsRes, winnerRes] = await Promise.allSettled([
        fetch(`/api/welcome_strings?country=${encodeURIComponent(country)}`),
        fetch('/api/geoip'),
        fetch('/api/stats'),
        fetch('/api/recent_winner')
    ]);

    // Translated UI strings (fall back to English on any error)
    let s = {
        greeting:         "Thank you for joining me from {country}!",
        games_globally:   "{n} games played globally",
        wallpaper_renews: "wallpaper renews in {n} days",
        last_winner:      "Last winner",
        thoughts:         "thoughts",
        moves:            "moves",
        subtitle:         "Easy/Medium/Hard sets move randomness \u00b7 Think Intensity (100\u20132000 sims) controls search depth \u2014 mix both to tune difficulty",
    };
    if (stringsRes.status === 'fulfilled' && stringsRes.value.ok) {
        try { s = await stringsRes.value.json(); } catch (_) {}
    }

    let wallpaperNote = '';
    if (infoRes.status === 'fulfilled' && infoRes.value.ok) {
        try {
            const info = await infoRes.value.json();
            const d = info.wallpaper_days_left;
            if (d !== null && d !== undefined) {
                wallpaperNote = d > 0
                    ? ` · ${t(s.wallpaper_renews, { n: d })}`
                    : ` · ${s.wallpaper_soon || 'wallpaper refreshing soon'}`;
            }
            // Cache-bust the background image using the file's mtime so the
            // browser fetches a fresh copy whenever a new image is generated.
            if (info.bg_mtime) {
                document.body.style.background =
                    `linear-gradient(rgba(5,5,20,0.6),rgba(5,5,20,0.6)), url('/static/cyberpunk_bg.png?v=${info.bg_mtime}')`;
                document.body.style.backgroundSize      = 'cover';
                document.body.style.backgroundPosition  = 'center';
                document.body.style.backgroundAttachment = 'fixed';
            }
        } catch (_) {}
    }

    let globalNote = '';
    if (statsRes.status === 'fulfilled' && statsRes.value.ok) {
        try {
            const stats = await statsRes.value.json();
            if (stats.total_games !== null && stats.total_games !== undefined) {
                globalNote = ` · ${t(s.games_globally, { n: stats.total_games.toLocaleString() })}`;
            }
        } catch (_) {}
    }

    let winnerNote = '';
    if (winnerRes.status === 'fulfilled' && winnerRes.value.ok) {
        try {
            const w = await winnerRes.value.json();
            if (w.winner) {
                const { name, difficulty, simulations, moves } = w.winner;
                const diff = difficulty.charAt(0).toUpperCase() + difficulty.slice(1);
                winnerNote = `<br><span style="font-size:11px;color:#ffe700;">` +
                    `🏆 ${escapeHtml(s.last_winner)}: ${escapeHtml(name)} — ${escapeHtml(diff)} / ${escapeHtml(String(simulations))} ${escapeHtml(s.thoughts)} / ${escapeHtml(String(moves))} ${escapeHtml(s.moves)}` +
                    `</span>`;
            }
        } catch (_) {}
    }

    const newsBanner = s.news_banner
        ? `<br><span style="font-size:11px;color:var(--neon-lime);">✨ ${escapeHtml(s.news_banner)}</span>`
        : '';

    msgEl.innerHTML =
        t(s.greeting, { country }) + globalNote + wallpaperNote +
        winnerNote +
        `<br><span style="font-size:11px;opacity:0.75;">${s.subtitle}</span>` +
        newsBanner;

    // Populate help modal with translated strings
    const helpTitle = document.getElementById('helpModalTitle');
    const helpRules = document.getElementById('helpRules');
    const helpClose = document.getElementById('helpCloseBtn');
    if (helpTitle) helpTitle.textContent = s.help_title || 'How to Play';
    if (helpRules) helpRules.innerHTML = [
        s.help_intro, s.help_fall, s.help_win, s.help_draw, s.help_tip
    ].map(r => `<li>${escapeHtml(r)}</li>`).join('');
    if (helpClose) helpClose.textContent = s.help_close || 'Got it!';

    // Auto-dismiss after 5 seconds to match progress bar
    setTimeout(() => {
        toast.style.animation = 'toast-slide-out 0.5s forwards';
        setTimeout(() => toast.remove(), 500);
    }, 5000);
}

// ── Leaderboard modal ─────────────────────────────────────────────────────────
(function () {
    const modal = document.getElementById('leaderboardModal');
    const btn   = document.getElementById('btnLeaderboard');
    const close = document.getElementById('lbCloseBtn');
    const list  = document.getElementById('lbList');
    if (!modal || !btn) return;

    function open() {
        modal.classList.remove('hidden');
        list.innerHTML = '<p class="lb-loading">Loading…</p>';
        fetch('/api/leaderboard')
            .then(r => r.json())
            .then(data => {
                const winners = data.winners || [];
                if (!winners.length) {
                    list.innerHTML = '<p class="lb-empty">No winners recorded yet. Be the first!</p>';
                    return;
                }
                list.innerHTML = winners.map((w, i) => `
                    <div class="lb-row">
                        <span class="lb-rank">#${i + 1}</span>
                        <span class="lb-name">${w.name}</span>
                        <span class="lb-meta">${w.difficulty} · ${w.simulations} sims · ${w.moves} moves</span>
                        <span class="lb-date">${w.date}</span>
                    </div>`).join('');
            })
            .catch(() => { list.innerHTML = '<p class="lb-empty">Could not load data.</p>'; });
    }

    btn.addEventListener('click', open);
    close.addEventListener('click', () => modal.classList.add('hidden'));
    modal.addEventListener('click', e => { if (e.target === modal) modal.classList.add('hidden'); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') modal.classList.add('hidden'); });
}());

// ── Help modal ────────────────────────────────────────────────────────────────
(function () {
    const modal  = document.getElementById('helpModal');
    const btn    = document.getElementById('btnHelp');
    const close  = document.getElementById('helpCloseBtn');
    if (!modal || !btn) return;

    btn.addEventListener('click', () => modal.classList.remove('hidden'));
    close.addEventListener('click', () => modal.classList.add('hidden'));
    modal.addEventListener('click', e => { if (e.target === modal) modal.classList.add('hidden'); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') modal.classList.add('hidden'); });
}());
