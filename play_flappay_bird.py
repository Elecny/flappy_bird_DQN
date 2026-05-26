import pygame
import numpy as np
import torch
import torch.nn as nn
from collections import deque
import random

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 复制必要的类定义 ====================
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

class FlappyBirdEnv:
    def __init__(self, render=True):
        self.render_mode = render
        if render:
            pygame.init()
            self.screen_width = 400
            self.screen_height = 600
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("Flappy Bird - AI Playing")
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
        if action == 1:
            self.bird_velocity = self.flap_strength
        
        self.bird_velocity += self.gravity
        self.bird_y += self.bird_velocity
        
        self.pipe_x -= 3
        
        if self.pipe_x < -self.pipe_width:
            self.pipe_x = 400
            self.pipe_top = random.randint(100, 400)
            self.score += 1
        
        bird_rect = pygame.Rect(50, self.bird_y - 15, 30, 30)
        top_pipe_rect = pygame.Rect(self.pipe_x, 0, self.pipe_width, self.pipe_top)
        bottom_pipe_rect = pygame.Rect(
            self.pipe_x, 
            self.pipe_top + self.pipe_gap, 
            self.pipe_width, 
            600 - self.pipe_top - self.pipe_gap
        )
        
        if (bird_rect.colliderect(top_pipe_rect) or 
            bird_rect.colliderect(bottom_pipe_rect) or
            self.bird_y > 600 or self.bird_y < 0):
            self.game_over = True
        
        self.frame += 1
        
        if self.render_mode:
            self.render()
        
        return self.get_state(), 0, self.game_over, self.score
    
    def render(self):
        if not self.render_mode:
            return
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        
        self.screen.fill((135, 206, 235))
        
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
        self.clock.tick(60)  # 控制游戏速度
    
    def close(self):
        if self.render_mode:
            pygame.quit()


# ==================== AI玩家 ====================
class AIPlayer:
    def __init__(self, model_path):
        self.device = device
        self.model = DQN(5, 2).to(device)
        self.load_model(model_path)
        
    def load_model(self, model_path):
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['policy_net_state_dict'])
            self.model.eval()
            print(f"Model loaded successfully from {model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def get_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_values = self.model(state_tensor)
        return np.argmax(action_values.cpu().data.numpy())


def play_game(model_path='flappy_bird_dqn_best.pth'):
    # 初始化环境和AI
    env = FlappyBirdEnv(render=True)
    ai_player = AIPlayer(model_path)
    
    # 游戏主循环
    running = True
    game_count = 0
    
    while running:
        game_count += 1
        print(f"\n=== Game {game_count} ===")
        
        state = env.reset()
        done = False
        
        while not done:
            # 处理退出事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        # 按空格键重新开始
                        done = True
            
            if not running:
                break
                
            # AI选择动作
            action = ai_player.get_action(state)
            
            # 执行动作
            state, _, done, score = env.step(action)
        
        if not running:
            break
            
        print(f"Final Score: {score}")
        
        # 短暂暂停后自动重新开始
        pygame.time.wait(1000)
    
    env.close()
    print("\nThanks for watching!")

if __name__ == "__main__":
    # 可以选择不同的模型文件
    model_path = 'flappy_bird_dqn_best.pth'  # 或 'flappy_bird_dqn.pth'
    play_game(model_path)