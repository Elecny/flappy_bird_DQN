import pygame
import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==================== Flappy Bird 游戏环境 ====================
class FlappyBirdEnv:
    def __init__(self, render=False):
        self.render_mode = render
        if render:
            pygame.init()
            self.screen_width = 400
            self.screen_height = 600
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("Flappy Bird - DQN Training")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)
        
        self.reset()
        
    def reset(self):
        self.bird_y = 300
        self.bird_velocity = 0
        self.gravity = 0.5
        self.flap_strength = -8
        
        self.pipe_x = 400
        self.pipe_gap = 150
        self.pipe_top = random.randint(100, 400)
        self.pipe_width = 60
        
        self.score = 0
        self.game_over = False
        self.frame = 0
        
        return self.get_state()
    
    def get_state(self):
        # 状态: 鸟的y位置, 鸟的速度, 下一个管道顶部位置, 下一个管道底部位置, 下一个管道x距离
        bird_y_normalized = self.bird_y / 600.0
        bird_vel_normalized = self.bird_velocity / 10.0
        pipe_top_normalized = self.pipe_top / 600.0
        pipe_bottom_normalized = (self.pipe_top + self.pipe_gap) / 600.0
        pipe_x_normalized = self.pipe_x / 400.0
        
        state = np.array([
            bird_y_normalized,
            bird_vel_normalized,
            pipe_top_normalized,
            pipe_bottom_normalized,
            pipe_x_normalized
        ], dtype=np.float32)
        
        return state
    
    def step(self, action):
        # action: 0 = 什么都不做, 1 = 拍打
        reward = 0.1  # 存活奖励
        
        # 处理动作
        if action == 1:
            self.bird_velocity = self.flap_strength
        
        # 更新鸟的位置
        self.bird_velocity += self.gravity
        self.bird_y += self.bird_velocity
        
        # 更新管道位置
        self.pipe_x -= 3
        
        # 生成新管道
        if self.pipe_x < -self.pipe_width:
            self.pipe_x = 400
            self.pipe_top = random.randint(100, 400)
            self.score += 1
            reward = 1.0  # 通过管道奖励
        
        # 碰撞检测
        bird_rect = pygame.Rect(50, self.bird_y - 15, 30, 30)
        top_pipe_rect = pygame.Rect(self.pipe_x, 0, self.pipe_width, self.pipe_top)
        bottom_pipe_rect = pygame.Rect(
            self.pipe_x, 
            self.pipe_top + self.pipe_gap, 
            self.pipe_width, 
            600 - self.pipe_top - self.pipe_gap
        )
        
        # 检查是否碰到管道或边界
        if (bird_rect.colliderect(top_pipe_rect) or 
            bird_rect.colliderect(bottom_pipe_rect) or
            self.bird_y > 600 or self.bird_y < 0):
            self.game_over = True
            reward = -1.0  # 死亡惩罚
        
        self.frame += 1
        
        if self.render_mode:
            self.render()
        
        return self.get_state(), reward, self.game_over, self.score
    
    def render(self):
        if not self.render_mode:
            return
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        
        self.screen.fill((135, 206, 235))  # 天空蓝
        
        # 画鸟
        pygame.draw.circle(self.screen, (255, 255, 0), (50, int(self.bird_y)), 15)
        
        # 画管道
        pygame.draw.rect(self.screen, (0, 255, 0), 
                        (self.pipe_x, 0, self.pipe_width, self.pipe_top))
        pygame.draw.rect(self.screen, (0, 255, 0), 
                        (self.pipe_x, self.pipe_top + self.pipe_gap, 
                         self.pipe_width, 600 - self.pipe_top - self.pipe_gap))
        
        # 显示分数
        score_text = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (10, 10))
        
        pygame.display.flip()
        self.clock.tick(60)
    
    def close(self):
        if self.render_mode:
            pygame.quit()


# ==================== DQN 网络 ====================
class DQN(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


# ==================== DQN Agent ====================
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=100000)
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.batch_size = 64
        self.update_target_every = 1000
        
        # 创建两个网络
        self.policy_net = DQN(state_size, action_size).to(device)
        self.target_net = DQN(state_size, action_size).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()
        
        self.train_step = 0
        
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state, training=True):
        if training and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        self.policy_net.eval()
        with torch.no_grad():
            action_values = self.policy_net(state)
        self.policy_net.train()
        
        return np.argmax(action_values.cpu().data.numpy())
    
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        
        # 从记忆中采样
        minibatch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([t[0] for t in minibatch])).to(device)
        actions = torch.LongTensor(np.array([t[1] for t in minibatch])).to(device)
        rewards = torch.FloatTensor(np.array([t[2] for t in minibatch])).to(device)
        next_states = torch.FloatTensor(np.array([t[3] for t in minibatch])).to(device)
        dones = torch.FloatTensor(np.array([t[4] for t in minibatch])).to(device)
        
        # 计算当前Q值
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # 计算目标Q值
        with torch.no_grad():
            max_next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * max_next_q_values
        
        # 计算损失
        loss = self.criterion(current_q_values, target_q_values.unsqueeze(1))
        
        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 更新目标网络
        self.train_step += 1
        if self.train_step % self.update_target_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            print(f"Target network updated at step {self.train_step}")
        
        return loss.item()
    
    def save(self, filepath):
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=device)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.epsilon = checkpoint['epsilon']
            print(f"Model loaded from {filepath}")
            return True
        return False


# ==================== 训练函数 ====================
def train_dqn(episodes=1000, render_every=100, save_every=30):
    env = FlappyBirdEnv(render=False)
    state_size = 5
    action_size = 2
    agent = DQNAgent(state_size, action_size)
    
    # 尝试加载已有模型
    if not agent.load('flappy_bird_dqn.pth'):
        print("Starting new training...")
    
    scores = []
    avg_scores = []
    best_score = 0
    
    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # 选择动作
            action = agent.act(state)
            
            # 执行动作
            next_state, reward, done, score = env.step(action)
            
            # 存储经验
            agent.remember(state, action, reward, next_state, done)
            
            # 训练
            loss = agent.replay()
            
            state = next_state
            total_reward += reward
        
        scores.append(score)
        avg_score = np.mean(scores[-100:])  # 最近100回合的平均分
        avg_scores.append(avg_score)
        
        print(f"Episode: {episode}/{episodes}, Score: {score}, "
              f"Avg Score: {avg_score:.2f}, Epsilon: {agent.epsilon:.3f}, "
              f"Memory: {len(agent.memory)}")
        
        # 保存最佳模型
        if score > best_score:
            best_score = score
            agent.save('flappy_bird_dqn_best.pth')
        
        # 定期保存
        if episode % save_every == 0:
            agent.save('flappy_bird_dqn.pth')
        
        # 定期渲染显示
        if episode % render_every == 0:
            render_env = FlappyBirdEnv(render=True)
            state = render_env.reset()
            done = False
            render_score = 0
            
            while not done:
                action = agent.act(state, training=False)
                state, _, done, render_score = render_env.step(action)
            
            render_env.close()
            print(f"Render Episode Score: {render_score}")
    
    # 保存最终模型
    agent.save('flappy_bird_dqn.pth')
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(scores)
    plt.title('Training Scores')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    
    plt.subplot(1, 2, 2)
    plt.plot(avg_scores)
    plt.title('Average Scores (Last 100 Episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Average Score')
    
    plt.tight_layout()
    plt.savefig('training_curve.png')
    plt.show()
    
    return agent


# ==================== 测试函数 ====================
def test_dqn(episodes=10):
    env = FlappyBirdEnv(render=True)
    state_size = 5
    action_size = 2
    agent = DQNAgent(state_size, action_size)
    
    if not agent.load('flappy_bird_dqn_best.pth'):
        print("No trained model found!")
        return
    
    total_scores = []
    
    for episode in range(1, episodes + 1):
        state = env.reset()
        done = False
        episode_score = 0
        
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
            
            action = agent.act(state, training=False)
            state, _, done, episode_score = env.step(action)
        
        total_scores.append(episode_score)
        print(f"Test Episode {episode}: Score = {episode_score}")
    
    env.close()
    print(f"\nAverage Score: {np.mean(total_scores):.2f}")
    print(f"Best Score: {max(total_scores)}")
    print(f"Worst Score: {min(total_scores)}")


# ==================== 主程序 ====================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        print("Starting testing mode...")
        test_dqn(episodes=10)
    else:
        print("Starting training mode...")
        print("To test a trained model, run: python script.py test")
        agent = train_dqn(episodes=2000, render_every=100, save_every=30)