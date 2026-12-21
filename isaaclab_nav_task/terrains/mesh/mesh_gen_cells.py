# terrain_builders.py
import numpy as np
import trimesh
from typing import Dict, Any

def build_ground(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """
    用兩個三角形生成一個正方形薄片。
    為防止物理引擎在 3D Box 與純 2D 平面交界處產生浮點數判定穿模，
    我們給予它 5 毫米 (0.005m) 的物理厚度，並將頂面對齊 Z=0。
    """
    h = 0.005  # 5mm 厚度緩衝
    box = trimesh.creation.box(extents=[cell_size, cell_size, h])
    z_offset = -h/2
    return box, z_offset


def build_low_platform(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """生成低平台標準 Box，中心在 (0,0,0)"""
    h = cfg['CELL_HEIGHT']['low_platform']
    box = trimesh.creation.box(extents=[cell_size, cell_size, h])
    z_offset = h/2
    return box, z_offset


def build_high_platform(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """生成高平台標準 Box，中心在 (0,0,0)"""
    h = cfg['CELL_HEIGHT']['high_platform']
    box = trimesh.creation.box(extents=[cell_size, cell_size, h])
    z_offset = h/2
    return box, z_offset


def build_mid_platform(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """生成半高平台標準 Box，中心在 (0,0,0)。輪式地形專用，形式同 build_low/high_platform。"""
    h = cfg['CELL_HEIGHT']['mid_platform']
    box = trimesh.creation.box(extents=[cell_size, cell_size, h])
    z_offset = h/2
    return box, z_offset


def build_ramp(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """
    構建標準向右（X軸正向）升高的坡道：一塊實心楔形，從 -X 邊的地面高度
    一路斜升到 +X 邊的半高平台高度。

    幾何約定與 build_stairs_numpy 完全一致：
      * 局部框架的 z 範圍是 [-H/2, +H/2]，回傳 z_offset = H/2，外層裝飾器把
        低端邊緣對齊 z=0、高端邊緣對齊 z=H；
      * 方向枚舉繞 Z 軸旋轉，枚舉名代表「平台在哪一側」。

    相較於階梯，坡道不需要側欄杆：楔形本身就是個凸實體，側面已經是封閉的實心面，
    不存在階梯那種踏面下的三角縫需要封死。
    """
    H = cfg['CELL_HEIGHT']['mid_platform']
    W = cell_size          # 坡道跑長 (X)
    L = cell_size          # 坡道寬度 (Y)

    x0, x1 = -W / 2.0, W / 2.0
    y0, y1 = -L / 2.0, L / 2.0
    z_floor, z_top = -H / 2.0, H / 2.0

    # X-Z 剖面是個直角三角形（底邊平貼 z=-H/2，斜邊由 x0 的低端升到 x1 的高端），
    # 沿 Y 擠出整個 cell 寬度。取凸包即得封閉實心楔形。
    pts = np.array([
        [x0, y0, z_floor], [x1, y0, z_floor], [x1, y0, z_top],
        [x0, y1, z_floor], [x1, y1, z_floor], [x1, y1, z_top],
    ], dtype=np.float64)
    ramp_mesh = trimesh.PointCloud(pts).convex_hull

    # 內部直接查閱來自 deepcopy 的 CELL_ENUMERATION 進行方向變換（同 build_stairs_numpy）
    enum = cfg['CELL_ENUMERATION']
    angle = 0.0
    if cell_type == enum['ramp_left']:     angle = np.pi
    elif cell_type == enum['ramp_up']:     angle = np.pi / 2.0
    elif cell_type == enum['ramp_down']:   angle = -np.pi / 2.0

    if angle != 0.0:
        ramp_mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))

    z_offset = H / 2.0
    return ramp_mesh, z_offset


def build_wall(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """生成高牆標準 Box，中心在 (0,0,0)"""
    h = cfg['CELL_HEIGHT']['wall']
    box = trimesh.creation.box(extents=[cell_size, cell_size, h])
    z_offset = h/2
    return box, z_offset


def build_pit(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """
    生成一個「實心」坑洞元件：一塊下沉到 z=-abs_depth 的實心坑底板，外加沿「非鄰坑側」
    豎起的實心擋牆，把坑底 (z=-abs_depth) 與地面 (z=0) 之間的豎直坑壁封死。

    為何不再用舊版的「頂部開口零厚度薄殼」(僅一張坑底面 + 幾道單面內牆)：
      * 薄殼的每個面都是零厚度單面，PhysX 對「機器人從哪一側穿透」判定不明確，且
        高速落下極易隧穿 (tunneling) 而直接掉出世界；
      * 上層 fix_normals() 對非封閉網格無法定向，坑底法線可能被翻成朝下而失去碰撞。
    改為實心 box 後，機器人可觸碰到的每個面都是某個實心方塊的外側面：背後有體積、
    碰撞方向明確，與 build_ground / build_low_platform / build_pillars 等其他實心
    builder 一致，不會再有穿透問題。

    幾何在局部框架就已對齊世界 Z（坑口頂面 z=0、坑底頂面 z=-abs_depth），故回傳
    z_offset = 0（與 build_pillars / build_furniture 約定一致）。

    若某一側緊鄰另一個坑洞，會透過 cfg['PIT_OPEN_SIDES']（由上層裝飾器依 cell_map
    鄰格算好後填入）得知，並省略該側擋牆，臨坑側留空；坑底板鋪滿整格，相鄰坑底自然
    焊接成連續坑洞。方向取自 {'front'(-Y), 'right'(+X), 'back'(+Y), 'left'(-X)}。
    """
    open_sides = cfg.get('PIT_OPEN_SIDES') or set()
    abs_depth  = abs(cfg['CELL_HEIGHT']['pit'])         # 坑深，例如 0.3 米
    wall_t     = cfg.get('PIT_WALL_THICKNESS', 0.1)     # 擋牆厚度（自坑壁向內）
    floor_t    = cfg.get('PIT_FLOOR_THICKNESS', 0.1)    # 坑底板厚度（站立面以下的實心厚度）
    half       = cell_size / 2.0

    parts = []

    # 1. 實心坑底板：鋪滿整格，頂面（站立面）對齊 z=-abs_depth，向下給 floor_t 厚度。
    #    給足厚度讓 PhysX 碰撞方向明確，機器人出生站在坑底時不會穿透。
    floor = trimesh.creation.box(extents=[cell_size, cell_size, floor_t])
    floor.apply_transform(trimesh.transformations.translation_matrix(
        [0.0, 0.0, -abs_depth - floor_t / 2.0]))
    parts.append(floor)

    # 2. 四道實心擋牆：外側面貼齊格邊、厚度向內，豎直填滿 z∈[-abs_depth, 0] 的坑壁。
    #    臨坑側 (open_sides) 留空，使相鄰坑底連續；牆做滿整條邊長，角落重疊無妨（皆實心）。
    wall_cz = -abs_depth / 2.0          # 牆中心 z（頂 z=0、底 z=-abs_depth）
    inner   = half - wall_t / 2.0       # 牆中心離格心距離（外側面恰落在 ±half）
    # (side_key, extents[x, y, z], center[x, y])
    wall_specs = [
        ('front', [cell_size, wall_t,   abs_depth], [0.0,   -inner]),  # -Y
        ('back',  [cell_size, wall_t,   abs_depth], [0.0,    inner]),  # +Y
        ('right', [wall_t,    cell_size, abs_depth], [ inner, 0.0]),   # +X
        ('left',  [wall_t,    cell_size, abs_depth], [-inner, 0.0]),   # -X
    ]
    for side, extents, (cx, cy) in wall_specs:
        if side in open_sides:
            continue
        wall = trimesh.creation.box(extents=extents)
        wall.apply_transform(trimesh.transformations.translation_matrix([cx, cy, wall_cz]))
        parts.append(wall)

    pit_mesh = trimesh.util.concatenate(parts)

    # 已在局部框架對齊好世界 Z（坑口 z=0），無需外部高度修正。
    z_offset = 0.0
    return pit_mesh, z_offset


def build_deep_pit(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """
    輪式地形專用的「深坑」：幾何構造與 build_pit 完全相同（實心坑底板 + 四周實心擋牆，
    臨坑側依 PIT_OPEN_SIDES 留空以便相鄰深坑焊接成連續坑洞），差別只在深度取自
    CELL_HEIGHT['deep_pit']（-1.5 m）而非 CELL_HEIGHT['pit']（-0.3 m）。

    與淺坑的語意差異在 flow graph 那一層，不在幾何：深坑不屬於任何連通群組，
    規劃器一律繞行；掉下去由 drop_termination / drop_penalty 懲罰。

    這裡刻意複製而非重構 build_pit，是為了不改動 G1 仍在使用的既有 builder。
    """
    open_sides = cfg.get('PIT_OPEN_SIDES') or set()
    abs_depth  = abs(cfg['CELL_HEIGHT']['deep_pit'])
    wall_t     = cfg.get('PIT_WALL_THICKNESS', 0.1)
    floor_t    = cfg.get('PIT_FLOOR_THICKNESS', 0.1)
    half       = cell_size / 2.0

    parts = []

    # 1. 實心坑底板：鋪滿整格，頂面（站立面）對齊 z=-abs_depth，向下給 floor_t 厚度。
    floor = trimesh.creation.box(extents=[cell_size, cell_size, floor_t])
    floor.apply_transform(trimesh.transformations.translation_matrix(
        [0.0, 0.0, -abs_depth - floor_t / 2.0]))
    parts.append(floor)

    # 2. 四道實心擋牆：外側面貼齊格邊、厚度向內，豎直填滿 z∈[-abs_depth, 0] 的坑壁。
    wall_cz = -abs_depth / 2.0
    inner   = half - wall_t / 2.0
    wall_specs = [
        ('front', [cell_size, wall_t,   abs_depth], [0.0,   -inner]),  # -Y
        ('back',  [cell_size, wall_t,   abs_depth], [0.0,    inner]),  # +Y
        ('right', [wall_t,    cell_size, abs_depth], [ inner, 0.0]),   # +X
        ('left',  [wall_t,    cell_size, abs_depth], [-inner, 0.0]),   # -X
    ]
    for side, extents, (cx, cy) in wall_specs:
        if side in open_sides:
            continue
        wall = trimesh.creation.box(extents=extents)
        wall.apply_transform(trimesh.transformations.translation_matrix([cx, cy, wall_cz]))
        parts.append(wall)

    deep_pit_mesh = trimesh.util.concatenate(parts)

    # 同 build_pit：局部框架已對齊世界 Z（坑口 z=0）。
    z_offset = 0.0
    return deep_pit_mesh, z_offset


def build_stairs_numpy(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """
    構建標準向右（X軸正向）升高的階梯：用 stair_num 根「實心方柱」堆疊而成，
    每一級都是從平整底面 z=-H/2 向上長到該級高度的方柱。

    相較於舊版的斜向薄殼（底面是對角斜面、側面只填了三角楔形），這版是個
    真正的實心階梯塊：
      * 底面平整 (z=-H/2 的完整矩形)，不再懸在對角線上；
      * 兩側端面被台階柱完全填滿，呈現完整的「下半實心 + 上方階梯」輪廓；
      * 最右側為一道豎直牆面。
    幾何中心對齊 (0, 0, 0)，再依方向枚舉繞 Z 軸旋轉。
    """
    H = cfg['CELL_HEIGHT']['high_platform']

    W = cell_size
    L = cell_size

    # 由目標踏面寬 (~30cm) 與級高 (~15cm) 反推階數：分別以 W、H 估出所需階數後取平均
    # 並四捨五入成整數，使階梯仍剛好鋪滿整個 cell（寬 W、總高 H），實際尺寸貼近目標。
    target_w = cfg.get('STAIR_STEP_WIDTH', 0.30)
    target_h = cfg.get('STAIR_STEP_HEIGHT', 0.15)
    stair_num = max(1, int(round(0.5 * (W / target_w + H / target_h))))

    dw = W / stair_num    # 每級台階的寬度 (X方向)
    dh = H / stair_num    # 每級台階的升高 (Z方向)

    # 逐級堆出實心方柱：第 i 級從底面 z=-H/2 一路長到 z=-H/2+(i+1)*dh。
    boxes = []
    for i in range(stair_num):
        col_h = (i + 1) * dh                          # 第 i 級頂面相對底面的累計高度
        box = trimesh.creation.box(extents=[dw, L, col_h])
        cx = -W / 2.0 + (i + 0.5) * dw                # 該級在 X 上的中心
        cz = -H / 2.0 + col_h / 2.0                   # 底面固定在 z=-H/2，柱中心隨高度上移
        box.apply_transform(trimesh.transformations.translation_matrix([cx, 0.0, cz]))
        boxes.append(box)

    # 兩側欄杆（封閉側牆）：在階梯左右兩個 Y 邊（y=±L/2）各立一道沿階梯勾配傾斜的
    # 實心側牆。牆的頂面是一條平直的斜線（與階梯坡度 H/W 平行，不是鋸齒狀），
    # 底邊一路落到地面 z=-H/2，把階梯側面踏面下的三角縫全部封死成實心牆。
    #   * STAIR_RAILING            : 是否生成欄杆 (預設 True)
    #   * STAIR_RAILING_HEIGHT     : 欄杆頂面高出踏面鼻線的高度 (m)
    #   * STAIR_RAILING_THICKNESS  : 欄杆在 Y 方向的厚度 (m)
    if cfg.get('STAIR_RAILING', True):
        rail_h = cfg.get('STAIR_RAILING_HEIGHT', 0.6)
        rail_t = cfg.get('STAIR_RAILING_THICKNESS', 0.05)
        slope = H / W                                 # 階梯坡度 (dz/dx)，鼻線即 z=slope*x+dh
        x0, x1 = -W / 2.0, W / 2.0
        zt0 = slope * x0 + dh + rail_h                 # 頂邊在兩端的高度（鼻線上方 rail_h）
        zt1 = slope * x1 + dh + rail_h
        z_floor = -H / 2.0                             # 底邊壓到地面，封死側面
        for sign in (1.0, -1.0):                       # +Y 與 -Y 兩側
            cy = sign * (L / 2.0 - rail_t / 2.0)       # 緊貼 cell 邊緣，向內留半個厚度
            y_lo, y_hi = cy - rail_t / 2.0, cy + rail_t / 2.0
            # 側牆在 X-Z 平面是個梯形（底邊平貼地面、頂邊沿斜率 slope），沿 Y 擠出 rail_t。
            pts = np.array([
                [x0, y_lo, z_floor], [x1, y_lo, z_floor],
                [x1, y_lo, zt1],     [x0, y_lo, zt0],
                [x0, y_hi, z_floor], [x1, y_hi, z_floor],
                [x1, y_hi, zt1],     [x0, y_hi, zt0],
            ], dtype=np.float64)
            boxes.append(trimesh.PointCloud(pts).convex_hull)

    stairs_mesh = trimesh.util.concatenate(boxes)

    # 內部直接查閱來自 deepcopy 的 CELL_ENUMERATION 進行方向變換
    enum = cfg['CELL_ENUMERATION']
    angle = 0.0
    if cell_type == enum['stairs_left']:     angle = np.pi
    elif cell_type == enum['stairs_up']:     angle = np.pi / 2.0
    elif cell_type == enum['stairs_down']:   angle = -np.pi / 2.0

    if angle != 0.0:
        rot_matrix = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        stairs_mesh.apply_transform(rot_matrix)

    # 階梯整體 z 範圍 [-H/2, +H/2]，對齊世界 Z=0 仍需上移半個總高。
    z_offset = H / 2.0
    return stairs_mesh, z_offset


def build_pillars(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """
    生成「散落數根豎直方柱」的 cell：一張可行走的地面薄片 + 若干隨機散佈的方柱。

    幾何約定（與其他 builder 一致）：
      * 整塊在「局部框架」建好，且**底面已對齊 Z=0**（地面薄片頂面、柱底都在 z=0），
        因此回傳 ``z_offset = 0``，外層裝飾器不需再做高度修正。
      * 地面薄片同 build_ground，給 5mm 物理厚度、頂面對齊 Z=0，確保柱間有實體地面可走。
      * 每根柱子是一個方柱（box），底面坐在 z=0、向上長到各自高度，散佈在 cell 內並留邊距，
        保證不越出 cell 邊界、不懸在格子外。

    隨機性取自 ``np.random``（與 generate_subterrain 一致）。可調參數從 cfg 讀取，
    缺省時用內建預設；要全域配置就在 TERRAIN_DATA 加同名常數，會自動透傳進來：
      * PILLAR_COUNT_RANGE : (min, max) 柱子數量（含端點）
      * PILLAR_SIZE_RANGE  : (min, max) 每根柱子的水平邊長 (m)
      * PILLAR_HEIGHT_RANGE: (min, max) 每根柱子的高度 (m)
      * PILLAR_EDGE_MARGIN : 柱子離 cell 邊界的最小留白 (m)
      * PILLAR_MIN_SPACING : 任兩根柱子之間的最小邊到邊淨距 (m)。透過拒絕採樣
        (rejection sampling) 保證；若反覆撞牆採不到合法位置就提早收手，實際柱數
        可能少於抽到的 n_pillars。設 0 等同關閉此約束（退回純隨機散佈）。

    注：難度相關的「柱子更多/更高」應在生成函數那層按 difficulty 調，builder 只負責建幾何。
    """
    count_range  = cfg.get('PILLAR_COUNT_RANGE',  (3, 6))
    size_range   = cfg.get('PILLAR_SIZE_RANGE',   (0.2, 0.45))
    height_range = cfg.get('PILLAR_HEIGHT_RANGE', (0.3, 1.0))
    edge_margin  = cfg.get('PILLAR_EDGE_MARGIN',  0.1)
    min_spacing  = cfg.get('PILLAR_MIN_SPACING',  0.0)

    meshes = []

    # 1. 地面薄片（柱間可行走地面），頂面對齊 Z=0
    h_ground = 0.005
    ground = trimesh.creation.box(extents=[cell_size, cell_size, h_ground])
    ground.apply_transform(trimesh.transformations.translation_matrix([0.0, 0.0, -h_ground / 2.0]))
    meshes.append(ground)

    # 2. 隨機散佈的方柱
    half = cell_size / 2.0
    n_pillars = int(np.random.randint(count_range[0], count_range[1] + 1))
    # 已放置柱子的紀錄 (cx, cy, w, d)，供拒絕採樣檢查淨距用
    placed = []
    # 每根柱子最多嘗試幾次擺位；撞牆撞滿就放棄該根，避免高密度下死迴圈
    max_tries = 30
    for _ in range(n_pillars):
        w = float(np.random.uniform(*size_range))   # X 邊長
        d = float(np.random.uniform(*size_range))   # Y 邊長
        h = float(np.random.uniform(*height_range)) # 柱高

        # 隨機中心，保證整根柱子（含半邊長 + 邊距）落在 cell 內
        lim_x = max(half - w / 2.0 - edge_margin, 0.0)
        lim_y = max(half - d / 2.0 - edge_margin, 0.0)

        cx = cy = None
        for _ in range(max_tries):
            tx = float(np.random.uniform(-lim_x, lim_x))
            ty = float(np.random.uniform(-lim_y, lim_y))
            # 邊到邊淨距：兩個軸對齊方柱在各軸上的間隙取較大者（>=0 表示未重疊）。
            # 任一軸的間隙 >= min_spacing 即代表兩柱在該方向至少隔開 min_spacing。
            ok = True
            for (px, py, pw, pd) in placed:
                gap_x = abs(tx - px) - (w + pw) / 2.0
                gap_y = abs(ty - py) - (d + pd) / 2.0
                if max(gap_x, gap_y) < min_spacing:
                    ok = False
                    break
            if ok:
                cx, cy = tx, ty
                break
        if cx is None:
            # 在容許嘗試內找不到滿足淨距的位置，跳過這根（實際柱數因而可能略少）
            continue
        placed.append((cx, cy, w, d))
        footprints = cfg.get('_PILLAR_FOOTPRINTS')
        current_cell = cfg.get('_CURRENT_CELL_RC')
        if footprints is not None and current_cell is not None:
            footprints.append((current_cell[0], current_cell[1], cx, cy, w, d))

        pillar = trimesh.creation.box(extents=[w, d, h])
        # 底面坐在 z=0：box 中心移到 (cx, cy, h/2)
        pillar.apply_transform(trimesh.transformations.translation_matrix([cx, cy, h / 2.0]))
        meshes.append(pillar)

    mesh = trimesh.util.concatenate(meshes)

    # 已在局部框架對齊好底面，無需額外抬升
    z_offset = 0.0
    return mesh, z_offset


def _make_table(cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float, float]:
    """造一張桌子（局部框架，桌中心在 X-Y 原點，桌腳底面坐在 z=0）。

    回傳 ``(mesh, table_w, table_d)``：除了幾何，還把抽到的桌面平面尺寸吐回去，
    讓外層據此計算椅子應擺多遠（緊貼桌邊）。桌子 = 一塊薄桌面板 + 四隻角落方腳。
    """
    lo, hi = cfg.get('FURNITURE_TABLE_SIZE_RANGE', (0.7, 0.9))
    top_h  = cfg.get('FURNITURE_TABLE_HEIGHT', 0.72)
    top_t  = cfg.get('FURNITURE_TABLE_TOP_THICK', 0.05)
    leg    = cfg.get('FURNITURE_LEG_SIZE', 0.06)

    w = float(np.random.uniform(lo, hi))   # 桌面 X 邊長
    d = float(np.random.uniform(lo, hi))   # 桌面 Y 邊長

    parts = []
    # 桌面板：頂面對齊 top_h，板厚 top_t
    top = trimesh.creation.box(extents=[w, d, top_t])
    top.apply_transform(trimesh.transformations.translation_matrix([0.0, 0.0, top_h - top_t / 2.0]))
    parts.append(top)

    # 四隻方腳：從 z=0 長到桌面板底 (top_h - top_t)，內縮半個腳寬避免懸在桌面外
    leg_h = top_h - top_t
    ox, oy = w / 2.0 - leg / 2.0, d / 2.0 - leg / 2.0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            box = trimesh.creation.box(extents=[leg, leg, leg_h])
            box.apply_transform(trimesh.transformations.translation_matrix([sx * ox, sy * oy, leg_h / 2.0]))
            parts.append(box)

    return trimesh.util.concatenate(parts), w, d


def _make_chair(cfg: Dict[str, Any]) -> trimesh.Trimesh:
    """造一張椅子（局部框架，座面中心在 X-Y 原點，椅腳底面坐在 z=0，靠背在 +Y 側）。

    椅子 = 座面板 + 四隻方腳 + 一片 +Y 側豎直靠背。外層把它平移到桌子某一邊、
    再繞 Z 旋轉，使靠背朝外（背對桌子）、座面朝向桌心。
    """
    seat   = cfg.get('FURNITURE_CHAIR_SEAT_SIZE', 0.38)
    seat_h = cfg.get('FURNITURE_CHAIR_SEAT_HEIGHT', 0.42)
    seat_t = cfg.get('FURNITURE_CHAIR_SEAT_THICK', 0.04)
    back_h = cfg.get('FURNITURE_CHAIR_BACK_HEIGHT', 0.85)
    back_t = cfg.get('FURNITURE_CHAIR_BACK_THICK', 0.04)
    leg    = cfg.get('FURNITURE_LEG_SIZE', 0.06)

    parts = []
    # 座面板：頂面對齊 seat_h
    seat_box = trimesh.creation.box(extents=[seat, seat, seat_t])
    seat_box.apply_transform(trimesh.transformations.translation_matrix([0.0, 0.0, seat_h - seat_t / 2.0]))
    parts.append(seat_box)

    # 四隻方腳：z=0 長到座面板底
    leg_h = seat_h - seat_t
    off = seat / 2.0 - leg / 2.0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            box = trimesh.creation.box(extents=[leg, leg, leg_h])
            box.apply_transform(trimesh.transformations.translation_matrix([sx * off, sy * off, leg_h / 2.0]))
            parts.append(box)

    # 靠背：貼 +Y 邊緣的豎板，從座面高一路長到 back_h
    back_z = back_h - seat_h
    back = trimesh.creation.box(extents=[seat, back_t, back_z])
    back.apply_transform(trimesh.transformations.translation_matrix(
        [0.0, seat / 2.0 - back_t / 2.0, seat_h + back_z / 2.0]))
    parts.append(back)

    return trimesh.util.concatenate(parts)


def build_furniture(cell_size: float, cell_type: int, cfg: Dict[str, Any]) -> tuple[trimesh.Trimesh, float]:
    """生成「一套餐桌椅 (dining set)」的 cell：可行走地面薄片 + 一張桌子 + 數張環繞椅子。

    取代不符現實的 1 公尺實心高臺，作為室內導航的真實障礙。幾何約定與 build_pillars
    一致：整塊在局部框架建好且**底面已對齊 Z=0**（地面薄片頂面、桌/椅腳底都在 z=0），
    故回傳 ``z_offset = 0``。

    為避免「永遠置中、椅子整齊貼四邊」那種死板感，整套家具加入隨機性：
      * 整組隨機偏航 (繞 Z 任意角度)，再隨機平移（在不越出 cell 的前提下夾住）；
      * 每張椅子沿桌邊滑動 (FURNITURE_CHAIR_SLIDE)、向外後拉 (FURNITURE_CHAIR_RADIAL)、
        並有小幅朝向擺動 (FURNITURE_CHAIR_YAW_JITTER)，像被人坐過挪動過；
      * 以 FURNITURE_BARE_TABLE_PROB 機率只擺一張光桌（書桌/邊几），不配椅子。
    桌子尺寸 X/Y 獨立抽樣 (FURNITURE_TABLE_SIZE_RANGE) 故有方有長。整組含邊距收在 cell 內
    (FURNITURE_EDGE_MARGIN)，不越界到鄰格。隨機性取自 ``np.random``（與其他生成函數一致）。
    """
    gap         = cfg.get('FURNITURE_CHAIR_GAP', 0.04)
    seat        = cfg.get('FURNITURE_CHAIR_SEAT_SIZE', 0.38)
    edge_margin = cfg.get('FURNITURE_EDGE_MARGIN', 0.10)
    cnt_lo, cnt_hi = cfg.get('FURNITURE_CHAIR_COUNT_RANGE', (2, 4))
    slide       = cfg.get('FURNITURE_CHAIR_SLIDE', 0.12)
    radial      = cfg.get('FURNITURE_CHAIR_RADIAL', 0.06)
    yaw_jit     = cfg.get('FURNITURE_CHAIR_YAW_JITTER', 0.26)
    bare_prob   = cfg.get('FURNITURE_BARE_TABLE_PROB', 0.15)

    meshes = []

    # 1. 地面薄片（桌椅之間可行走的地面），頂面對齊 Z=0（同 build_ground / build_pillars）。
    #    地面維持滿格、軸對齊，不隨家具旋轉。
    h_ground = 0.005
    ground = trimesh.creation.box(extents=[cell_size, cell_size, h_ground])
    ground.apply_transform(trimesh.transformations.translation_matrix([0.0, 0.0, -h_ground / 2.0]))
    meshes.append(ground)

    # 2. 在局部框架（桌心在原點）組出整套家具，最後再整體旋轉+平移。
    group = []
    table, table_w, table_d = _make_table(cfg)
    group.append(table)

    # 椅子沿桌子四個正向邊擺放，靠背朝外、座面朝桌心，隨機選取 n_chairs 張並逐張抖動。
    # 每邊：(外向法線 n, 沿邊切線 t, 桌中心到該邊的半距, _make_chair 靠背轉到朝外的角度)。
    if np.random.random() >= bare_prob:
        sides = [
            (np.array([0.0,  1.0]), np.array([1.0, 0.0]), table_d / 2.0,  0.0),         # +Y 北
            (np.array([0.0, -1.0]), np.array([1.0, 0.0]), table_d / 2.0,  np.pi),       # -Y 南
            (np.array([1.0,  0.0]), np.array([0.0, 1.0]), table_w / 2.0, -np.pi / 2.0), # +X 東
            (np.array([-1.0, 0.0]), np.array([0.0, 1.0]), table_w / 2.0,  np.pi / 2.0), # -X 西
        ]
        n_chairs = int(np.random.randint(cnt_lo, cnt_hi + 1))
        order = np.random.permutation(len(sides))[:n_chairs]
        for k in order:
            n, t, base_half, angle = sides[k]
            dist = base_half + gap + seat / 2.0 + float(np.random.uniform(0.0, radial))
            center = dist * n + float(np.random.uniform(-slide, slide)) * t
            chair = _make_chair(cfg)
            chair.apply_transform(trimesh.transformations.rotation_matrix(
                angle + float(np.random.uniform(-yaw_jit, yaw_jit)), [0, 0, 1]))
            chair.apply_transform(trimesh.transformations.translation_matrix([center[0], center[1], 0.0]))
            group.append(chair)

    group_mesh = trimesh.util.concatenate(group)

    # 3. 整組隨機偏航
    group_mesh.apply_transform(trimesh.transformations.rotation_matrix(
        float(np.random.uniform(0.0, 2.0 * np.pi)), [0, 0, 1]))

    # 4. 整組隨機平移，夾在 [-limit, limit] 內保證不越出 cell。limit = half - 邊距。
    #    旋轉後依實際 XY 包圍盒算出每軸可移動範圍 [a, b]；組件比格子大時退回置中。
    limit = cell_size / 2.0 - edge_margin
    lo, hi = group_mesh.bounds[0, :2], group_mesh.bounds[1, :2]
    shift = []
    for ax in range(2):
        a, b = -limit - lo[ax], limit - hi[ax]   # dx 須落在 [a, b]
        shift.append(float(np.random.uniform(a, b)) if a <= b else float((a + b) / 2.0))
    group_mesh.apply_transform(trimesh.transformations.translation_matrix([shift[0], shift[1], 0.0]))
    meshes.append(group_mesh)

    mesh = trimesh.util.concatenate(meshes)

    # 已在局部框架對齊好底面，無需額外抬升
    z_offset = 0.0
    return mesh, z_offset
