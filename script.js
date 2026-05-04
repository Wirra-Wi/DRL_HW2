const env = {
    rows: 4,
    cols: 12,
    start: { row: 3, col: 0 },
    goal: { row: 3, col: 11 },
    cliff: [],
};

const directions = [
    { dr: -1, dc: 0, label: '↑' },
    { dr: 0, dc: 1, label: '→' },
    { dr: 1, dc: 0, label: '↓' },
    { dr: 0, dc: -1, label: '←' },
];

function buildCliff() {
    env.cliff = [];
    for (let c = 1; c < env.cols - 1; c += 1) {
        env.cliff.push({ row: env.rows - 1, col: c });
    }
}

buildCliff();

function createMatrix(rows, cols, value = 0) {
    return Array.from({ length: rows }, () => Array.from({ length: cols }, () => value));
}

function createQ() {
    return Array.from({ length: env.rows }, () =>
        Array.from({ length: env.cols }, () =>
            Array.from({ length: directions.length }, () => 0)
        )
    );
}

function stateToKey(row, col) {
    return `${row},${col}`;
}

function isCliff(row, col) {
    return env.cliff.some(cell => cell.row === row && cell.col === col);
}

function insideGrid(row, col) {
    return row >= 0 && row < env.rows && col >= 0 && col < env.cols;
}

function getNextState(row, col, action) {
    const next = {
        row: row + directions[action].dr,
        col: col + directions[action].dc,
    };
    if (!insideGrid(next.row, next.col)) {
        return { row, col };
    }
    return next;
}

function rewardAndReset(row, col, nextRow, nextCol) {
    if (nextRow === env.goal.row && nextCol === env.goal.col) {
        return { reward: -1, done: true, nextRow, nextCol };
    }
    if (isCliff(nextRow, nextCol)) {
        return { reward: -100, done: false, nextRow: env.start.row, nextCol: env.start.col };
    }
    return { reward: -1, done: false, nextRow, nextCol };
}

class SimpleRNG {
    constructor(seed = 123456) {
        this.seed = seed % 2147483647;
        if (this.seed <= 0) this.seed += 2147483646;
    }
    next() {
        this.seed = (this.seed * 16807) % 2147483647;
        return (this.seed - 1) / 2147483646;
    }
    choice(array) {
        return array[Math.floor(this.next() * array.length)];
    }
}

function chooseAction(Q, row, col, epsilon, rng) {
    if (rng.next() < epsilon) {
        return rng.choice([0, 1, 2, 3]);
    }
    const values = Q[row][col];
    let best = 0;
    for (let i = 1; i < values.length; i += 1) {
        if (values[i] > values[best]) best = i;
    }
    return best;
}

function argmax(array) {
    let best = 0;
    for (let i = 1; i < array.length; i += 1) {
        if (array[i] > array[best]) best = i;
    }
    return best;
}

function step(row, col, action) {
    const next = getNextState(row, col, action);
    return rewardAndReset(row, col, next.row, next.col);
}

function train(method, episodes, epsilon, alpha, gamma, seed = 12345) {
    const rng = new SimpleRNG(seed);
    const Q = createQ();
    const totalRewards = [];

    for (let ep = 0; ep < episodes; ep += 1) {
        let row = env.start.row;
        let col = env.start.col;
        let total = 0;
        let action = chooseAction(Q, row, col, epsilon, rng);
        let done = false;
        let steps = 0;

        while (!done && steps < 1000) {
            const { reward, done: doneNow, nextRow, nextCol } = step(row, col, action);
            total += reward;
            let nextAction = null;
            if (method === 'SARSA' && !doneNow) {
                nextAction = chooseAction(Q, nextRow, nextCol, epsilon, rng);
            }
            const qValue = Q[row][col][action];
            const target = method === 'Q-learning'
                ? reward + (doneNow ? 0 : gamma * Math.max(...Q[nextRow][nextCol]))
                : reward + (doneNow ? 0 : gamma * Q[nextRow][nextCol][nextAction]);
            Q[row][col][action] += alpha * (target - qValue);

            if (doneNow) {
                done = true;
            } else {
                row = nextRow;
                col = nextCol;
                action = method === 'Q-learning' ? chooseAction(Q, row, col, epsilon, rng) : nextAction;
            }
            steps += 1;
        }
        totalRewards.push(total);
    }
    return { Q, totalRewards };
}

function movingAverage(values, period = 20) {
    const averaged = [];
    let sum = 0;
    for (let i = 0; i < values.length; i += 1) {
        sum += values[i];
        if (i >= period) sum -= values[i - period];
        averaged.push(sum / Math.min(i + 1, period));
    }
    return averaged;
}

function buildPolicy(Q) {
    return Q.map(row => row.map(cell => argmax(cell)));
}

function followGreedyPath(policy) {
    const path = [];
    let row = env.start.row;
    let col = env.start.col;
    const visited = new Set();
    for (let step = 0; step < env.rows * env.cols * 2; step += 1) {
        const key = stateToKey(row, col);
        if (visited.has(key)) break;
        visited.add(key);
        path.push({ row, col });
        if (row === env.goal.row && col === env.goal.col) break;
        const action = policy[row][col];
        const next = getNextState(row, col, action);
        if (next.row === row && next.col === col) break;
        if (isCliff(next.row, next.col)) break;
        row = next.row;
        col = next.col;
    }
    return path;
}

function renderGrid(gridId, policy, path) {
    const grid = document.getElementById(gridId);
    grid.innerHTML = '';
    grid.style.gridTemplateColumns = `repeat(${env.cols}, 1fr)`;
    for (let r = 0; r < env.rows; r += 1) {
        for (let c = 0; c < env.cols; c += 1) {
            const cell = document.createElement('div');
            cell.className = 'cell';
            const isStart = r === env.start.row && c === env.start.col;
            const isGoal = r === env.goal.row && c === env.goal.col;
            const isCliffCell = isCliff(r, c);
            if (isStart) {
                cell.classList.add('start');
                cell.textContent = 'S';
            } else if (isGoal) {
                cell.classList.add('goal');
                cell.textContent = 'G';
            } else if (isCliffCell) {
                cell.classList.add('cliff');
                cell.textContent = '✕';
            } else {
                const arrow = document.createElement('span');
                arrow.className = 'arrow';
                arrow.textContent = directions[policy[r][c]].label;
                cell.appendChild(arrow);
            }
            if (path.some(item => item.row === r && item.col === c)) {
                cell.classList.add('path');
            }
            grid.appendChild(cell);
        }
    }
}

function setEnvSize(rows, cols) {
    env.rows = rows;
    env.cols = cols;
    env.start = { row: rows - 1, col: 0 };
    env.goal = { row: rows - 1, col: cols - 1 };
    buildCliff();
}

function showMessage(message, isError = false) {
    const summary = document.getElementById('summary');
    summary.textContent = message;
    summary.style.color = isError ? '#c0392b' : '#222';
}

async function fetchTrain(method) {
    const envRowsEl = document.getElementById('envRows');
    if (!envRowsEl) {
        throw new Error('envRows input not found');
    }
    const rows = Number(envRowsEl.value);
    const envColsEl = document.getElementById('envCols');
    if (!envColsEl) {
        throw new Error('envCols input not found');
    }
    const cols = Number(envColsEl.value);
    const episodesEl = document.getElementById('episodes');
    if (!episodesEl) {
        throw new Error('episodes input not found');
    }
    const episodes = Number(episodesEl.value);
    const epsilonEl = document.getElementById('epsilon');
    if (!epsilonEl) {
        throw new Error('epsilon input not found');
    }
    const epsilon = Number(epsilonEl.value);
    const alphaEl = document.getElementById('alpha');
    if (!alphaEl) {
        throw new Error('alpha input not found');
    }
    const alpha = Number(alphaEl.value);
    const gammaEl = document.getElementById('gamma');
    if (!gammaEl) {
        throw new Error('gamma input not found');
    }
    const gamma = Number(gammaEl.value);

    const response = await fetch('/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rows, cols, episodes, epsilon, alpha, gamma, method }),
    });

    if (!response.ok) {
        const errorData = await response.json().catch(() => null);
        const message = errorData?.error || '後端驗證失敗，請檢查參數。';
        throw new Error(message);
    }

    return response.json();
}

function renderComparison(qData, sData) {
    const labels = qData.totalRewards.map((_, idx) => idx + 1);
    const datasets = [
        {
            label: 'Q-learning',
            data: qData.totalRewards,
            borderColor: '#ff7f50',
            backgroundColor: 'rgba(255,127,80,0.16)',
            tension: 0.25,
        },
        {
            label: 'SARSA',
            data: sData.totalRewards,
            borderColor: '#4a7ef4',
            backgroundColor: 'rgba(74,126,244,0.16)',
            tension: 0.25,
        }
    ];
    const smoothDatasets = [
        {
            label: 'Q-learning (MA20)',
            data: qData.smoothRewards,
            borderColor: '#ff7f50',
            backgroundColor: 'rgba(255,127,80,0.14)',
            tension: 0.25,
        },
        {
            label: 'SARSA (MA20)',
            data: sData.smoothRewards,
            borderColor: '#4a7ef4',
            backgroundColor: 'rgba(74,126,244,0.14)',
            tension: 0.25,
        }
    ];
    rewardChart = createOrUpdateChart('rewardChart', labels, datasets, rewardChart);
    smoothChart = createOrUpdateChart('smoothChart', labels, smoothDatasets, smoothChart);
    const qMean = qData.totalRewards.reduce((acc, v) => acc + v, 0) / qData.totalRewards.length;
    const sMean = sData.totalRewards.reduce((acc, v) => acc + v, 0) / sData.totalRewards.length;
    const qLast = qData.smoothRewards.slice(-20).reduce((acc, v) => acc + v, 0) / Math.min(20, qData.smoothRewards.length);
    const sLast = sData.smoothRewards.slice(-20).reduce((acc, v) => acc + v, 0) / Math.min(20, sData.smoothRewards.length);
    const faster = qData.smoothRewards[qData.smoothRewards.length - 1] > sData.smoothRewards[sData.smoothRewards.length - 1] ? 'Q-learning' : 'SARSA';
    showMessage(`訓練完成：\nQ-learning 平均獎勵 ${qMean.toFixed(2)}，最後 20 回合平均 ${qLast.toFixed(2)}\nSARSA 平均獎勵 ${sMean.toFixed(2)}，最後 20 回合平均 ${sLast.toFixed(2)}\n收斂趨勢較快：${faster}`);
    setEnvSize(qData.rows, qData.cols);
    renderGrid('gridQ', qData.policy, qData.path);
    renderGrid('gridS', sData.policy, sData.path);
}
            backgroundColor: 'rgba(255,127,80,0.16)',
            tension: 0.25,
        },
        {
            label: 'SARSA',
            data: sData.totalRewards,
            borderColor: '#4a7ef4',
            backgroundColor: 'rgba(74,126,244,0.16)',
            tension: 0.25,
        }
    ];
    const smoothDatasets = [
        {
            label: 'Q-learning (MA20)',
            data: qData.smoothRewards,
            borderColor: '#ff7f50',
            backgroundColor: 'rgba(255,127,80,0.14)',
            tension: 0.25,
        },
        {
            label: 'SARSA (MA20)',
            data: sData.smoothRewards,
            borderColor: '#4a7ef4',
            backgroundColor: 'rgba(74,126,244,0.14)',
            tension: 0.25,
        }
    ];
    rewardChart = createOrUpdateChart('rewardChart', labels, datasets, rewardChart);
    smoothChart = createOrUpdateChart('smoothChart', labels, smoothDatasets, smoothChart);
    const qMean = qData.totalRewards.reduce((acc, v) => acc + v, 0) / qData.totalRewards.length;
    const sMean = sData.totalRewards.reduce((acc, v) => acc + v, 0) / sData.totalRewards.length;
    const qLast = qData.smoothRewards.slice(-20).reduce((acc, v) => acc + v, 0) / Math.min(20, qData.smoothRewards.length);
    const sLast = sData.smoothRewards.slice(-20).reduce((acc, v) => acc + v, 0) / Math.min(20, sData.smoothRewards.length);
    const faster = qData.smoothRewards[qData.smoothRewards.length - 1] > sData.smoothRewards[sData.smoothRewards.length - 1] ? 'Q-learning' : 'SARSA';
    showMessage(`訓練完成：\nQ-learning 平均獎勵 ${qMean.toFixed(2)}，最後 20 回合平均 ${qLast.toFixed(2)}\nSARSA 平均獎勵 ${sMean.toFixed(2)}，最後 20 回合平均 ${sLast.toFixed(2)}\n收斂趨勢較快：${faster}`);
    renderGrid(qData.policy, qData.path);
}

function renderSingle(result) {
    const labels = result.totalRewards.map((_, idx) => idx + 1);
    const datasets = [
        {
            label: result.method,
            data: result.totalRewards,
            borderColor: result.method === 'Q-learning' ? '#ff7f50' : '#4a7ef4',
            backgroundColor: result.method === 'Q-learning' ? 'rgba(255,127,80,0.16)' : 'rgba(74,126,244,0.16)',
            tension: 0.25,
        }
    ];
    const smoothDatasets = [
        {
            label: `${result.method} (MA20)`,
            data: result.smoothRewards,
            borderColor: result.method === 'Q-learning' ? '#ff7f50' : '#4a7ef4',
            backgroundColor: result.method === 'Q-learning' ? 'rgba(255,127,80,0.14)' : 'rgba(74,126,244,0.14)',
            tension: 0.25,
        }
    ];
    rewardChart = createOrUpdateChart('rewardChart', labels, datasets, rewardChart);
    smoothChart = createOrUpdateChart('smoothChart', labels, smoothDatasets, smoothChart);
    const meanValue = result.totalRewards.reduce((acc, v) => acc + v, 0) / result.totalRewards.length;
    showMessage(`${result.method} 訓練完成，平均獎勵 ${meanValue.toFixed(2)}`);
    renderGrid('grid', result.policy, result.path);
}

let rewardChart = null;
let smoothChart = null;

function createOrUpdateChart(elementId, labels, datasets, existingChart) {
    const ctx = document.getElementById(elementId).getContext('2d');
    if (existingChart) {
        existingChart.data.labels = labels;
        existingChart.data.datasets = datasets;
        existingChart.update();
        return existingChart;
    }
    return new Chart(ctx, {
        type: 'line',
        data: { labels, datasets },
        options: {
            responsive: true,
            interaction: { mode: 'index', intersect: false },
            plugins: { legend: { position: 'top' } },
            elements: {
                line: { borderWidth: 1 },
                point: { radius: 0 }
            },
            scales: {
                x: { title: { display: true, text: '回合 (Episode)' } },
                y: { title: { display: true, text: '累積獎勵' } }
            }
        }
    });
}

function displaySummary(results) {
    const summary = document.getElementById('summary');
    const qMean = (results.QLearning.meanReward).toFixed(2);
    const sMean = (results.SARSA.meanReward).toFixed(2);
    const qLast = results.QLearning.lastReward.toFixed(2);
    const sLast = results.SARSA.lastReward.toFixed(2);
    const faster = results.QLearning.convergedFaster ? 'Q-learning' : 'SARSA';
    summary.textContent = `訓練完成：
Q-learning 平均回合累積獎勵 ${qMean}，最後 20 回合平均 ${qLast}
SARSA 平均回合累積獎勵 ${sMean}，最後 20 回合平均 ${sLast}
根據移動平均收斂效果，${faster} 收斂趨勢較快。
Q-learning 更偏向風險策略；SARSA 較為穩定、保守。\n`;
}

function compareConvergence(qSmooth, sSmooth) {
    const qRecent = qSmooth.slice(-30).reduce((a, b) => a + b, 0) / Math.min(30, qSmooth.length);
    const sRecent = sSmooth.slice(-30).reduce((a, b) => a + b, 0) / Math.min(30, sSmooth.length);
    const qStdev = Math.sqrt(qSmooth.reduce((acc, v) => acc + (v - qRecent) ** 2, 0) / Math.max(1, qSmooth.length - 1));
    const sStdev = Math.sqrt(sSmooth.reduce((acc, v) => acc + (v - sRecent) ** 2, 0) / Math.max(1, sSmooth.length - 1));
    return { qRecent, sRecent, qStdev, sStdev };
}

async function trainAndRender() {
    try {
        showMessage('正在送出訓練請求，請稍候...');
        const promises = ['Q-learning', 'SARSA'].map(method => fetchTrain(method));
        const results = await Promise.all(promises);
        setEnvSize(results[0].rows, results[0].cols);

        renderComparison(results[0], results[1]);
    } catch (error) {
        showMessage(error.message, true);
    }
}

function initialize() {
    const button = document.getElementById('trainBoth');
    if (!button) {
        console.error('Button trainBoth not found');
        return;
    }
    button.addEventListener('click', () => trainAndRender());
    buildCliff();
    const gridQ = document.getElementById('gridQ');
    if (!gridQ) {
        console.error('GridQ not found');
        return;
    }
    gridQ.style.gridTemplateColumns = `repeat(${env.cols}, 1fr)`;
    const gridS = document.getElementById('gridS');
    if (!gridS) {
        console.error('GridS not found');
        return;
    }
    gridS.style.gridTemplateColumns = `repeat(${env.cols}, 1fr)`;
}

initialize();
