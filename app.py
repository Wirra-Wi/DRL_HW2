from flask import Flask, render_template, request, jsonify
import json

app = Flask(__name__, template_folder='templates', static_folder='static')

def validate_params(rows, cols, episodes, epsilon, alpha, gamma):
    """驗證訓練參數"""
    errors = []
    
    if not (4 <= rows <= 8):
        errors.append("rows 必須在 4 到 8 之間")
    if not (4 <= cols <= 15):
        errors.append("cols 必須在 4 到 15 之間")
    if not (100 <= episodes <= 2500):
        errors.append("episodes 必須在 100 到 2500 之間")
    if not (0 <= epsilon <= 1):
        errors.append("epsilon 必須在 0 到 1 之間")
    if not (0 <= alpha <= 1):
        errors.append("alpha 必須在 0 到 1 之間")
    if not (0 <= gamma <= 1):
        errors.append("gamma 必須在 0 到 1 之間")
    
    return errors

def create_cliff(rows, cols):
    """建立懸崖位置列表"""
    cliff = []
    for c in range(1, cols - 1):
        cliff.append({"row": rows - 1, "col": c})
    return cliff

def argmax_with_preference(values):
    """從值中選擇最大索引，並在平局時優先向右/向下。"""
    preference = [1, 2, 3, 0]  # right, down, left, up
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best] or (values[i] == values[best] and preference.index(i) < preference.index(best)):
            best = i
    return best

def build_policy(Q):
    """從 Q 表建立策略"""
    policy = []
    for row in Q:
        policy_row = []
        for cell in row:
            policy_row.append(argmax_with_preference(cell))
        policy.append(policy_row)
    return policy

def follow_greedy_path(policy, rows, cols, cliff_positions):
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    start_row, start_col = rows - 1, 0
    goal_row, goal_col = rows - 1, cols - 1
    cliff_set = {(c["row"], c["col"]) for c in cliff_positions}
    
    path = []
    row, col = start_row, start_col
    visited_count = {}  # ← 加這個
    
    for _ in range(rows * cols * 100):
        path.append({"row": row, "col": col})
        if row == goal_row and col == goal_col:
            break
        
        # 偵測迴圈
        key = (row, col)
        visited_count[key] = visited_count.get(key, 0) + 1
        if visited_count[key] > 10:  # 同一格走超過10次就是卡住了
            print(f"SARSA path stuck at ({row}, {col})")
            break
            
        action = policy[row][col]
        dr, dc = directions[action]
        next_row, next_col = row + dr, col + dc
        if not (0 <= next_row < rows and 0 <= next_col < cols):
            next_row, next_col = row, col
        if (next_row, next_col) in cliff_set:
            next_row, next_col = start_row, start_col
        row, col = next_row, next_col
    return path

def train_algorithm(method, episodes, epsilon, alpha, gamma, rows, cols, seed=12345):
    """訓練 Q-learning 或 SARSA"""
    import random
    
    random.seed(seed)
    
    # 初始化 Q 表
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    Q = [[[0.0 for _ in range(4)] for _ in range(cols)] for _ in range(rows)]
    
    start_row, start_col = rows - 1, 0
    goal_row, goal_col = rows - 1, cols - 1
    cliff_positions = create_cliff(rows, cols)
    cliff_set = {(c["row"], c["col"]) for c in cliff_positions}
    
    total_rewards = []
    
    for episode in range(episodes):
        row, col = start_row, start_col
        total_reward = 0
        
        # ε-greedy 選擇初始行動
        if random.random() < epsilon:
            action = random.randint(0, 3)
        else:
            action = argmax_with_preference(Q[row][col])
        
        done = False
        steps = 0
        
        while not done and steps < 1000:
            dr, dc = directions[action]
            next_row, next_col = row + dr, col + dc
            
            # 邊界檢查
            if not (0 <= next_row < rows and 0 <= next_col < cols):
                next_row, next_col = row, col
            
            # 計算獎勵和完成狀態
            if next_row == goal_row and next_col == goal_col:
                reward = -1
                done = True
            elif (next_row, next_col) in cliff_set:
                reward = -100
                next_row, next_col = start_row, start_col
            else:
                reward = -1
            
            total_reward += reward
            
            # 選擇下一個行動
            if method == 'SARSA':
                if random.random() < epsilon:
                    next_action = random.randint(0, 3)
                else:
                    next_action = argmax_with_preference(Q[next_row][next_col])
            
            # 更新 Q 值
            current_q = Q[row][col][action]
            if method == 'Q-learning':
                max_next_q = max(Q[next_row][next_col])
                target = reward + (0 if done else gamma * max_next_q)
            else:  # SARSA
                target = reward + (0 if done else gamma * Q[next_row][next_col][next_action])
            
            Q[row][col][action] += alpha * (target - current_q)
            
            if done:
                done = True
            else:
                row, col = next_row, next_col
                action = next_action if method == 'SARSA' else (
                    random.randint(0, 3) if random.random() < epsilon
                    else argmax_with_preference(Q[row][col])
                )
            
            steps += 1
        
        total_rewards.append(total_reward)
    
    # 建立策略和路徑
    policy = build_policy(Q)
    path = follow_greedy_path(policy, rows, cols, cliff_positions)
    
    return {
        "totalRewards": total_rewards,
        "policy": policy,
        "path": path,
        "rows": rows,
        "cols": cols
    }

def moving_average(values, period=20):
    """計算移動平均"""
    averaged = []
    s = 0
    for i, v in enumerate(values):
        s += v
        if i >= period:
            s -= values[i - period]
        averaged.append(s / min(i + 1, period))
    return averaged

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train():
    try:
        data = request.get_json()
        rows = int(data.get('rows', 4))
        cols = int(data.get('cols', 12))
        episodes = int(data.get('episodes', 500))
        epsilon = float(data.get('epsilon', 0.1))
        alpha = float(data.get('alpha', 0.1))
        gamma = float(data.get('gamma', 0.9))
        method = data.get('method', 'Q-learning')
        
        # 驗證參數
        errors = validate_params(rows, cols, episodes, epsilon, alpha, gamma)
        if errors:
            return jsonify({"error": ", ".join(errors)}), 400
        
        # 訓練
        result = train_algorithm(method, episodes, epsilon, alpha, gamma, rows, cols)
        result['smoothRewards'] = moving_average(result['totalRewards'], period=20)
        result['method'] = method
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
