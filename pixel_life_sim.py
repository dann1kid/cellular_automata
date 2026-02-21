"""
AgentLifeSim - абстрактные агенты, ускорено Taichi + NumPy + double buffering.
"""

import pygame
import random
import numpy as np

try:
    import taichi as ti
except ImportError:
    ti = None

GRID_SIZE = 256
MAX_AGENTS = 100_000
REPRODUCE_THRESHOLD = 10  # reproduce when energy > 10
INITIAL_ENERGY = 50
MOVE_COST = 0.3         # энергия за шаг движения
ENERGY_DECAY = 0.2       # энергия за тик (метаболизм)
PAINT_INTENSITY = 0.08
# Питание: агенты потребляют краску на клетке и получают энергию
PAINT_TO_ENERGY = 3.0    # конверсия 1 ед. краски -> 3 энергии
MAX_EAT_PER_TICK = 4.0   # макс. энергии за тик от еды
DECAY_RATE = 0.92

# Agent types: 0=slow (speed 1, blue), 1=fast (speed 3, red)
BASE_SPEED = [1, 3]
TYPE_COLORS = [(0, 0, 255), (255, 0, 0)]  # blue, red

DIRECTIONS = [
    (0, -1), (1, -1), (1, 0), (1, 1),
    (0, 1), (-1, 1), (-1, 0), (-1, -1)
]
DIRS_ARR = np.array(DIRECTIONS, dtype=np.int32)

# Taichi init (CPU fallback, use ti.vulkan or ti.cuda if available)
if ti is not None:
    try:
        ti.init(arch=ti.vulkan, default_fp=ti.f32)
    except Exception:
        try:
            ti.init(arch=ti.cuda, default_fp=ti.f32)
        except Exception:
            ti.init(arch=ti.cpu, default_fp=ti.f32)


def _hsv_to_rgb_vec(h, s, v):
    """Vectorized HSV->RGB for numpy arrays."""
    h = np.clip(h, 0, 360)
    c = v * s
    x = c * (1 - np.abs((h / 60) % 2 - 1))
    m = v - c
    r = np.where(h < 60, c, np.where(h < 120, x, np.where(h < 180, 0, np.where(h < 240, 0, np.where(h < 300, x, c)))))
    g = np.where(h < 60, x, np.where(h < 120, c, np.where(h < 180, c, np.where(h < 240, x, np.where(h < 300, 0, 0)))))
    b = np.where(h < 60, 0, np.where(h < 120, 0, np.where(h < 180, x, np.where(h < 240, c, np.where(h < 300, c, x)))))
    return np.clip((r + m) * 255, 0, 255), np.clip((g + m) * 255, 0, 255), np.clip((b + m) * 255, 0, 255)


if ti is not None:
    # Taichi fields
    agents_x = ti.field(ti.i32, shape=MAX_AGENTS)
    agents_y = ti.field(ti.i32, shape=MAX_AGENTS)
    agents_energy = ti.field(ti.f32, shape=MAX_AGENTS)
    agents_dir = ti.field(ti.i32, shape=MAX_AGENTS)
    agents_type = ti.field(ti.i32, shape=MAX_AGENTS)      # 0=slow, 1=fast
    agents_speed_factor = ti.field(ti.f32, shape=MAX_AGENTS)
    agents_alive = ti.field(ti.i32, shape=MAX_AGENTS)
    n_agents = ti.field(ti.i32, shape=())

    # Occupancy grid for collision detection (-1 = empty)
    cell_agent = ti.field(ti.i32, shape=(GRID_SIZE, GRID_SIZE))

    # Double buffer paint grids
    paint_grid_front = ti.Vector.field(3, ti.f32, shape=(GRID_SIZE, GRID_SIZE))
    paint_grid_back = ti.Vector.field(3, ti.f32, shape=(GRID_SIZE, GRID_SIZE))

    @ti.kernel
    def clear_agents():
        for i in range(MAX_AGENTS):
            agents_alive[i] = 0
        n_agents[None] = 0

    @ti.kernel
    def seed_food(amount: ti.f32):
        """Начальная пища на сетке для старта симуляции."""
        for i, j in paint_grid_front:
            paint_grid_front[i, j][0] = amount * 0.33
            paint_grid_front[i, j][1] = amount * 0.34
            paint_grid_front[i, j][2] = amount * 0.33
        for i, j in paint_grid_back:
            paint_grid_back[i, j][0] = amount * 0.33
            paint_grid_back[i, j][1] = amount * 0.34
            paint_grid_back[i, j][2] = amount * 0.33

    @ti.func
    def hsv_to_rgb(h: ti.f32, s: ti.f32, v: ti.f32) -> ti.types.vector(3, ti.f32):
        c = v * s
        x = c * (1 - ti.abs((h / 60) % 2 - 1))
        m = v - c
        r, g, bb = c, x, 0.0
        if h >= 60:
            r, g, bb = x, c, 0.0
        if h >= 120:
            r, g, bb = 0.0, c, x
        if h >= 180:
            r, g, bb = 0.0, x, c
        if h >= 240:
            r, g, bb = x, 0.0, c
        if h >= 300:
            r, g, bb = c, 0.0, x
        return ti.Vector([(r + m), (g + m), (bb + m)])

    @ti.kernel
    def step_decay():
        for i, j in paint_grid_back:
            paint_grid_back[i, j] = paint_grid_front[i, j] * DECAY_RATE

    @ti.kernel
    def step_paint():
        n = n_agents[None]
        for k in range(n):
            if agents_alive[k] == 1:
                x = agents_x[k] % GRID_SIZE
                y = agents_y[k] % GRID_SIZE
                e = agents_energy[k]
                atype = agents_type[k]
                # type 0 = blue, type 1 = red
                r = 1.0 if atype == 1 else 0.0
                g = 0.0
                b = 1.0 if atype == 0 else 0.0
                intensity = ti.min(1.0, e * 0.02) * PAINT_INTENSITY
                paint_grid_back[y, x][0] += r * intensity
                paint_grid_back[y, x][1] += g * intensity
                paint_grid_back[y, x][2] += b * intensity

    @ti.func
    def get_dir_delta(d: ti.i32) -> ti.types.vector(2, ti.i32):
        dx, dy = 0, 0
        if d == 0:
            dx, dy = 0, -1
        elif d == 1:
            dx, dy = 1, -1
        elif d == 2:
            dx, dy = 1, 0
        elif d == 3:
            dx, dy = 1, 1
        elif d == 4:
            dx, dy = 0, 1
        elif d == 5:
            dx, dy = -1, 1
        elif d == 6:
            dx, dy = -1, 0
        else:
            dx, dy = -1, -1
        return ti.Vector([dx, dy])

    @ti.kernel
    def step_build_occupancy():
        for i, j in cell_agent:
            cell_agent[i, j] = -1
        n = n_agents[None]
        for k in range(n):
            if agents_alive[k] == 1:
                x = agents_x[k]
                y = agents_y[k]
                if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                    cell_agent[x, y] = k

    @ti.kernel
    def step_move_and_reproduce():
        ti.loop_config(serialize=True)
        n = n_agents[None]
        for k in range(n):
            if agents_alive[k] == 1:
                delta = get_dir_delta(agents_dir[k])
                dx = delta[0]
                dy = delta[1]

                # Eat: consume paint at current cell for energy
                px = agents_x[k] % GRID_SIZE
                py = agents_y[k] % GRID_SIZE
                pvec = paint_grid_back[py, px]
                food = pvec[0] + pvec[1] + pvec[2]
                if food > 0.01:
                    eaten = ti.min(food * 0.4, MAX_EAT_PER_TICK / PAINT_TO_ENERGY)
                    gain = eaten * PAINT_TO_ENERGY
                    agents_energy[k] += gain
                    f = ti.max(0.0, 1.0 - eaten / food)
                    paint_grid_back[py, px][0] = pvec[0] * f
                    paint_grid_back[py, px][1] = pvec[1] * f
                    paint_grid_back[py, px][2] = pvec[2] * f

                # Energy decay each tick
                agents_energy[k] -= ENERGY_DECAY

                # Reproduce when energy > 10
                if agents_energy[k] > REPRODUCE_THRESHOLD:
                    agents_energy[k] *= 0.5
                    child_e = agents_energy[k]
                    # Child position: try adjacent cell in direction
                    nx = agents_x[k] + dx
                    ny = agents_y[k] + dy
                    nx = ti.max(0, ti.min(GRID_SIZE - 1, nx))
                    ny = ti.max(0, ti.min(GRID_SIZE - 1, ny))
                    # Mutate speed_factor: parent * random(0.8-1.2), clamp 0.5-2.0
                    mut = 0.8 + ti.random() * 0.4
                    child_sf = agents_speed_factor[k] * mut
                    child_sf = ti.max(0.5, ti.min(2.0, child_sf))
                    child_d = (agents_dir[k] + ti.cast(ti.random() * 3 - 1, ti.i32)) % 8
                    if child_d < 0:
                        child_d += 8
                    nn = n_agents[None]
                    if nn < MAX_AGENTS - 1 and (nx != agents_x[k] or ny != agents_y[k]):
                        if cell_agent[nx, ny] < 0:
                            agents_x[nn] = nx
                            agents_y[nn] = ny
                            agents_energy[nn] = child_e
                            agents_dir[nn] = child_d
                            agents_type[nn] = agents_type[k]
                            agents_speed_factor[nn] = child_sf
                            agents_alive[nn] = 1
                            cell_agent[nx, ny] = nn
                            n_agents[None] = nn + 1

                # Move: steps = base_speed * speed_factor. slow=1, fast=3
                base = 1 if agents_type[k] == 0 else 3
                steps_f = ti.cast(base, ti.f32) * agents_speed_factor[k]
                steps = ti.cast(ti.max(1, ti.cast(ti.floor(steps_f + 0.5), ti.i32)), ti.i32)

                ox = agents_x[k]
                oy = agents_y[k]
                for _ in range(steps):
                    nx = ox + dx
                    ny = oy + dy
                    # Bounds check - no passing through walls
                    if nx < 0 or nx >= GRID_SIZE or ny < 0 or ny >= GRID_SIZE:
                        break
                    # Collision check - no passing through other agents
                    other = cell_agent[nx, ny]
                    if other >= 0 and other != k:
                        break
                    cell_agent[ox, oy] = -1
                    ox = nx
                    oy = ny
                    cell_agent[ox, oy] = k

                agents_x[k] = ox
                agents_y[k] = oy
                agents_energy[k] -= MOVE_COST

                if agents_energy[k] <= 0:
                    agents_alive[k] = 0
                    if 0 <= ox < GRID_SIZE and 0 <= oy < GRID_SIZE:
                        cell_agent[ox, oy] = -1

    @ti.kernel
    def swap_buffers():
        for i, j in paint_grid_front:
            paint_grid_front[i, j] = paint_grid_back[i, j]


def _run_taichi_step():
    step_decay()
    step_build_occupancy()
    step_paint()
    step_move_and_reproduce()
    swap_buffers()


# Fallback: pure NumPy (no Taichi)
class NumpySim:
    """NumPy-only simulation when Taichi unavailable."""

    def __init__(self):
        self.width = self.height = GRID_SIZE
        self.paint_front = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
        self.paint_back = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.float32)
        # x, y, energy, dir, type, speed_factor, alive
        self.agents = np.zeros((MAX_AGENTS, 7), dtype=np.float32)
        self.n = 0

    def _add(self, x, y, e, d, agent_type=0, speed_factor=1.0):
        if self.n >= MAX_AGENTS:
            return
        self.agents[self.n] = [x % GRID_SIZE, y % GRID_SIZE, e, d, agent_type,
                               max(0.5, min(2.0, speed_factor)), 1]
        self.n += 1

    def random_init(self, count=500):
        seed = 0.04  # начальная пища
        self.paint_front[:] = np.array([seed * 0.33, seed * 0.34, seed * 0.33], dtype=np.float32)
        self.paint_back[:] = self.paint_front
        self.agents[:, 6] = 0
        self.n = 0
        for _ in range(count):
            atype = random.randint(0, 1)
            sf = random.uniform(0.5, 2.0)
            self._add(random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1),
                     INITIAL_ENERGY, random.randint(0, 7), atype, sf)

    def add_agents(self, x, y, radius=5, count=10):
        for _ in range(count):
            dx, dy = random.randint(-radius, radius), random.randint(-radius, radius)
            atype = random.randint(0, 1)
            sf = random.uniform(0.5, 2.0)
            self._add(x + dx, y + dy, INITIAL_ENERGY, random.randint(0, 7), atype, sf)

    def update(self):
        alive = self.agents[:, 6] == 1
        self.paint_back[:] = self.paint_front * DECAY_RATE
        x = self.agents[alive, 0].astype(int)
        y = self.agents[alive, 1].astype(int)
        e = self.agents[alive, 2]
        atype = self.agents[alive, 4].astype(int)
        # Type 0 = blue, type 1 = red (RGB 0-255 scale for paint accumulation)
        r = np.where(atype == 0, 0.0, 255.0)
        g = 0.0
        b = np.where(atype == 0, 255.0, 0.0)
        intensity = np.minimum(1.0, e * 0.02) * PAINT_INTENSITY
        np.add.at(self.paint_back, (y, x, 0), r * intensity / 255)
        np.add.at(self.paint_back, (y, x, 1), g * intensity / 255)
        np.add.at(self.paint_back, (y, x, 2), b * intensity / 255)
        self.paint_front[:] = self.paint_back

        # Build occupancy
        occupancy = np.full((GRID_SIZE, GRID_SIZE), -1, dtype=np.int32)
        alive_idx = np.where(alive)[0]
        for idx in alive_idx:
            gx, gy = int(self.agents[idx, 0]), int(self.agents[idx, 1])
            if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                occupancy[gy, gx] = idx

        # Eat: consume paint for energy
        for idx in alive_idx:
            gx, gy = int(self.agents[idx, 0]), int(self.agents[idx, 1])
            food = float(np.sum(self.paint_front[gy, gx]))
            if food > 0.01:
                eaten = min(food * 0.4, MAX_EAT_PER_TICK / PAINT_TO_ENERGY)
                gain = eaten * PAINT_TO_ENERGY
                self.agents[idx, 2] += gain
                f = max(0.0, 1.0 - eaten / food)
                self.paint_front[gy, gx] *= f

        # Energy decay
        self.agents[alive, 2] -= ENERGY_DECAY

        # Process each agent: reproduce, then move with collision
        for k in alive_idx:
            if self.agents[k, 6] != 1:
                continue
            d = int(self.agents[k, 3])
            dx, dy = DIRS_ARR[d, 0], DIRS_ARR[d, 1]
            ox, oy = int(self.agents[k, 0]), int(self.agents[k, 1])

            # Reproduce when energy > 10
            if self.agents[k, 2] > REPRODUCE_THRESHOLD and self.n < MAX_AGENTS - 1:
                self.agents[k, 2] *= 0.5
                nx = np.clip(ox + dx, 0, GRID_SIZE - 1)
                ny = np.clip(oy + dy, 0, GRID_SIZE - 1)
                if occupancy[ny, nx] < 0 or occupancy[ny, nx] == k:
                    mut = 0.8 + random.random() * 0.4
                    child_sf = np.clip(self.agents[k, 5] * mut, 0.5, 2.0)
                    cd = (d + random.randint(-1, 1)) % 8
                    self._add(nx, ny, self.agents[k, 2], cd, int(self.agents[k, 4]), child_sf)
                    occupancy[ny, nx] = self.n - 1

            # Move with collision
            base = 1 if int(self.agents[k, 4]) == 0 else 3
            steps = max(1, int(round(base * self.agents[k, 5])))
            nx, ny = ox, oy
            for _ in range(steps):
                tx, ty = nx + dx, ny + dy
                if tx < 0 or tx >= GRID_SIZE or ty < 0 or ty >= GRID_SIZE:
                    break
                other = occupancy[ty, tx]
                if other >= 0 and other != k:
                    break
                occupancy[ny, nx] = -1
                nx, ny = tx, ty
                occupancy[ny, nx] = k

            self.agents[k, 0] = nx
            self.agents[k, 1] = ny
            self.agents[k, 2] -= MOVE_COST

        self.agents[self.agents[:, 2] <= 0, 6] = 0
        alive_mask = self.agents[:, 6] == 1
        n_alive = int(np.sum(alive_mask))
        if n_alive > 0:
            self.agents[:n_alive] = self.agents[alive_mask].copy()
        self.n = n_alive
        self.agents[n_alive:, 6] = 0

    def get_paint(self):
        return np.clip(self.paint_front, 0, 255).astype(np.uint8)

    def get_agents(self):
        alive = self.agents[:, 6] == 1
        return self.agents[alive, :6]


class AgentLifeSim:
    """Симуляция: Taichi или NumPy fallback."""

    def __init__(self):
        self.width = self.height = GRID_SIZE
        self.use_taichi = ti is not None
        if self.use_taichi:
            clear_agents()
        self.numpy_sim = NumpySim() if not self.use_taichi else None

    def random_init(self, count=500):
        if self.use_taichi:
            clear_agents()
            seed_food(0.12)  # начальная пища на сетке
            for _ in range(count):
                atype = random.randint(0, 1)  # 0=slow, 1=fast
                sf = random.uniform(0.5, 2.0)
                _spawn_taichi(random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1),
                             INITIAL_ENERGY, random.randint(0, 7), atype, sf)
        else:
            self.numpy_sim.random_init(count)

    def add_agents(self, x, y, radius=5, count=10):
        if self.use_taichi:
            for _ in range(count):
                dx, dy = random.randint(-radius, radius), random.randint(-radius, radius)
                atype = random.randint(0, 1)
                sf = random.uniform(0.5, 2.0)
                _spawn_taichi((x + dx) % GRID_SIZE, (y + dy) % GRID_SIZE, INITIAL_ENERGY,
                             random.randint(0, 7), atype, sf)
        else:
            self.numpy_sim.add_agents(x, y, radius, count)

    def update(self):
        if self.use_taichi:
            _run_taichi_step()
        else:
            self.numpy_sim.update()

    def get_render_array(self):
        """Returns (H, W, 3) uint8 RGB."""
        if self.use_taichi:
            arr = paint_grid_front.to_numpy()
            return np.clip(arr * 255, 0, 255).astype(np.uint8)
        return self.numpy_sim.get_paint()

    def get_agent_count(self):
        if self.use_taichi:
            return n_agents[None]
        return self.numpy_sim.n


def _spawn_taichi(x, y, e, d, agent_type=0, speed_factor=1.0):
    n = n_agents[None]
    if n < MAX_AGENTS:
        agents_x[n] = x
        agents_y[n] = y
        agents_energy[n] = e
        agents_dir[n] = d
        agents_type[n] = agent_type
        agents_speed_factor[n] = max(0.5, min(2.0, speed_factor))
        agents_alive[n] = 1
        n_agents[None] = n + 1


UI_BAR_HEIGHT = 36
SPEED_OPTIONS = [0.25, 0.5, 1.0, 2.0, 4.0]


def main():
    pygame.init()
    scale = 2
    grid_h = GRID_SIZE * scale
    win_size = (GRID_SIZE * scale, grid_h + UI_BAR_HEIGHT)
    screen = pygame.display.set_mode(win_size, pygame.DOUBLEBUF | pygame.HWSURFACE)
    pygame.display.set_caption("AgentLifeSim — Taichi/NumPy + double buffer")
    clock = pygame.time.Clock()

    buffer_surf = pygame.Surface((GRID_SIZE, GRID_SIZE))

    sim = AgentLifeSim()
    sim.random_init(count=4000)

    running = True
    paused = False
    brush_mode = False  # по умолчанию без кисти — симуляция развивается сама
    speed_idx = 2  # 1.0x by default
    last_brush_pos = None
    AUTO_SPAWN_THRESHOLD = 300  # автоподсев при падении популяции

    # UI layout
    pad = 8
    btn_h = 24
    font = pygame.font.Font(None, 22)

    def make_btn(x, w):
        return pygame.Rect(x, grid_h + (UI_BAR_HEIGHT - btn_h) // 2, w, btn_h)

    def get_ui_rects():
        x = pad
        pause_w = font.size("Пауза" if not paused else "Старт")[0] + 16
        pause_rect = make_btn(x, pause_w)
        x += pause_w + pad
        speed_w = font.size("Скорость 4x")[0] + 50
        speed_rect = make_btn(x, speed_w)
        minus_rect = pygame.Rect(speed_rect.right - 44, speed_rect.y, 18, btn_h)
        plus_rect = pygame.Rect(speed_rect.right - 22, speed_rect.y, 18, btn_h)
        x += speed_w + pad
        brush_w = font.size("Кисть Вкл")[0] + 16
        brush_rect = make_btn(x, brush_w)
        return pause_rect, speed_rect, brush_rect, minus_rect, plus_rect

    def draw_ui():
        pause_rect, speed_rect, brush_rect, minus_rect, plus_rect = get_ui_rects()
        bar_rect = pygame.Rect(0, grid_h, win_size[0], UI_BAR_HEIGHT)
        pygame.draw.rect(screen, (30, 30, 35), bar_rect)
        pygame.draw.line(screen, (60, 60, 65), (0, grid_h), (win_size[0], grid_h), 1)

        pause_color = (80, 120, 80) if paused else (120, 80, 80)
        pygame.draw.rect(screen, pause_color, pause_rect, border_radius=4)
        pygame.draw.rect(screen, (100, 100, 110), pause_rect, 1, border_radius=4)
        screen.blit(font.render("Старт" if paused else "Пауза", True, (220, 220, 220)), (pause_rect.x + 6, pause_rect.y + 4))

        pygame.draw.rect(screen, (45, 45, 55), speed_rect, border_radius=4)
        pygame.draw.rect(screen, (80, 80, 90), speed_rect, 1, border_radius=4)
        spd = SPEED_OPTIONS[speed_idx]
        spd_txt = f"{spd}x" if spd >= 1 else f"{spd}x"
        screen.blit(font.render(f"Скорость: {spd_txt}", True, (200, 200, 200)), (speed_rect.x + 6, speed_rect.y + 4))
        pygame.draw.rect(screen, (60, 60, 70), minus_rect, border_radius=3)
        pygame.draw.rect(screen, (60, 60, 70), plus_rect, border_radius=3)
        screen.blit(font.render("-", True, (200, 200, 200)), (minus_rect.x + 5, minus_rect.y + 2))
        screen.blit(font.render("+", True, (200, 200, 200)), (plus_rect.x + 5, plus_rect.y + 2))

        brush_color = (70, 90, 120) if brush_mode else (60, 60, 65)
        pygame.draw.rect(screen, brush_color, brush_rect, border_radius=4)
        pygame.draw.rect(screen, (80, 80, 90), brush_rect, 1, border_radius=4)
        screen.blit(font.render("Кисть Вкл" if brush_mode else "Кисть Выкл", True, (220, 220, 220)), (brush_rect.x + 6, brush_rect.y + 4))

        x = brush_rect.right + pad
        screen.blit(font.render(f"Агентов: {sim.get_agent_count()}", True, (160, 160, 170)), (x, grid_h + (UI_BAR_HEIGHT - btn_h) // 2))
        hint = " R — сброс"
        screen.blit(font.render(hint, True, (100, 100, 110)), (win_size[0] - font.size(hint)[0] - pad, grid_h + 8))

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim.random_init(count=4000)
                elif event.key == pygame.K_b:
                    brush_mode = not brush_mode
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if my < grid_h:
                    if event.button == 1:
                        gx, gy = mx // scale, my // scale
                        if brush_mode:
                            sim.add_agents(gx, gy, radius=3, count=15)
                            last_brush_pos = (gx, gy)
                        else:
                            sim.add_agents(gx, gy, radius=5, count=30)
                else:
                    pause_rect, speed_rect, brush_rect, minus_rect, plus_rect = get_ui_rects()
                    if pause_rect.collidepoint(mx, my):
                        paused = not paused
                    elif brush_rect.collidepoint(mx, my):
                        brush_mode = not brush_mode
                    elif minus_rect.collidepoint(mx, my):
                        speed_idx = max(0, speed_idx - 1)
                    elif plus_rect.collidepoint(mx, my):
                        speed_idx = min(len(SPEED_OPTIONS) - 1, speed_idx + 1)

        # Continuous brush drawing
        if brush_mode and pygame.mouse.get_pressed()[0]:
            mx, my = pygame.mouse.get_pos()
            if my < grid_h:
                gx, gy = mx // scale, my // scale
                if last_brush_pos != (gx, gy):
                    sim.add_agents(gx, gy, radius=2, count=5)
                    last_brush_pos = (gx, gy)
        else:
            last_brush_pos = None

        # Simulation step (speed control)
        spd = SPEED_OPTIONS[speed_idx]
        if not paused:
            if spd >= 1:
                for _ in range(int(spd)):
                    sim.update()
            else:
                if random.random() < spd:
                    sim.update()
            # Автоподсев: если популяция упала — добавляем новых агентов
            if sim.get_agent_count() < AUTO_SPAWN_THRESHOLD:
                cx = random.randint(GRID_SIZE // 4, 3 * GRID_SIZE // 4)
                cy = random.randint(GRID_SIZE // 4, 3 * GRID_SIZE // 4)
                sim.add_agents(cx, cy, radius=15, count=80)

        # Render grid
        arr = sim.get_render_array()
        arr_swapped = np.transpose(arr, (1, 0, 2))
        pygame.surfarray.blit_array(buffer_surf, arr_swapped)
        scaled = pygame.transform.scale(buffer_surf, (win_size[0], grid_h))
        screen.fill((0, 0, 0))
        screen.blit(scaled, (0, 0))

        draw_ui()

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
