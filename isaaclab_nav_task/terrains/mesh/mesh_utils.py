import copy
import functools
import numpy as np
import trimesh as tm
from typing import Callable

# 導入你的工廠模組與配置
from .. import TERRAIN_DATA as st_cfg   # CELL_ENUMERATION / CELL_SIZE / CELL_HEIGHT 等常數都在 TERRAIN_DATA
from . import mesh_gen_cells as builders

# 建立外部枚舉與工廠函數之間的映射表
BUILDER_MAP = {
    st_cfg.CELL_ENUMERATION['ground']:        builders.build_ground,
    st_cfg.CELL_ENUMERATION['low_platform']:  builders.build_low_platform,
    st_cfg.CELL_ENUMERATION['high_platform']: builders.build_high_platform,
    st_cfg.CELL_ENUMERATION['wall']:          builders.build_wall,
    st_cfg.CELL_ENUMERATION['pit']:           builders.build_pit,

    # 所有方向的階梯都由內建方向旋轉的 build_stairs_numpy 處理
    st_cfg.CELL_ENUMERATION['stairs_right']:  builders.build_stairs_numpy,
    st_cfg.CELL_ENUMERATION['stairs_left']:   builders.build_stairs_numpy,
    st_cfg.CELL_ENUMERATION['stairs_up']:     builders.build_stairs_numpy,
    st_cfg.CELL_ENUMERATION['stairs_down']:   builders.build_stairs_numpy,

    st_cfg.CELL_ENUMERATION['pillars']:       builders.build_pillars,

    # 一套餐桌椅 (dining set)：桌 + 環繞椅子，取代不符現實的高臺
    st_cfg.CELL_ENUMERATION['furniture']:     builders.build_furniture,

    # --- 輪式地形專用 cell（G1 的地形不會生成這些，映射純屬新增）---
    st_cfg.CELL_ENUMERATION['mid_platform']:  builders.build_mid_platform,
    # 所有方向的坡道都由內建方向旋轉的 build_ramp 處理
    st_cfg.CELL_ENUMERATION['ramp_right']:    builders.build_ramp,
    st_cfg.CELL_ENUMERATION['ramp_left']:     builders.build_ramp,
    st_cfg.CELL_ENUMERATION['ramp_up']:       builders.build_ramp,
    st_cfg.CELL_ENUMERATION['ramp_down']:     builders.build_ramp,
    # 深坑 (-1.5 m)：幾何同淺坑，語意是不可通行的負障礙
    st_cfg.CELL_ENUMERATION['deep_pit']:      builders.build_deep_pit,
}

# 需要「相鄰同型坑洞打通擋牆」處理的 cell 型別。淺坑與深坑各自成群：兩者深度不同，
# 相鄰時不該焊接，所以下方是拿當前格的型別去比對鄰格，而不是比對某個固定型別。
PIT_LIKE_TYPES = frozenset({
    st_cfg.CELL_ENUMERATION['pit'],
    st_cfg.CELL_ENUMERATION['deep_pit'],
})


def cell_map_to_mesh(func: Callable):
    """
    裝飾器：將生成二維藍圖（cell_map）的函數直接包裝成 3D Mesh 輸出。
    負責一條龍完成：配置複製 -> 幾何件獲取 -> 空間矩陣變換 -> 頂點焊接優化。

    使用 functools.wraps，使外部 (例如 previewer) 可透過 ``func.__wrapped__``
    取得未包裝的原函數，直接拿到 raw cell_map 做 2D 視覺化。
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        subterrain_cfg = args[1] if len(args) > 1 else kwargs.get("cfg")
        # 1. 執行原函數，獲取二維 NumPy 地圖藍圖
        cell_map = func(*args, **kwargs)
        if cell_map is None:
            raise ValueError("被裝飾的函數必須返回一個有效二維 numpy 陣列 (cell_map)。")

        rows, cols = cell_map.shape
        all_meshes = []

        # 2. 俐落地直接對 st_cfg (TERRAIN_DATA) 進行 deepcopy 傳遞給工廠
        cfg = copy.deepcopy({k: v for k, v in st_cfg.__dict__.items() if not k.startswith('__')})
        cfg['_PILLAR_FOOTPRINTS'] = []
        cell_size    = cfg['CELL_SIZE']
        # 整塊 subterrain 的尺寸 (含 border)，與 isaaclab 強制下發的 cfg.size 一致。
        full_size    = cfg['SUB_TERRAIN_SIZE']
        border_width = cfg['SUB_TERRAIN_BORDER_WIDTH']
        # 內部格子網格只覆蓋 [border, full-border] 這塊，邊框 (border ring) 另外補地面。

        pit_type = cfg['CELL_ENUMERATION']['pit']

        # 3. 遍歷地圖，調度幾何件 (內部格子整體偏移 border_width，騰出邊框)
        for r in range(rows):
            for c in range(cols):
                cell_type = cell_map[r, c]
                builder_func = BUILDER_MAP.get(cell_type)

                if builder_func is not None:
                    # 坑洞特例：偵測四向鄰格是否同為坑洞，把需要打通的牆面方向
                    # 透過 cfg 傳給 build_pit（維持所有工廠統一簽名），讓相鄰坑洞
                    # 合併為連續坑洞，消除中間隔斷。
                    if cell_type in PIT_LIKE_TYPES:
                        open_sides = set()
                        if r + 1 < rows and cell_map[r + 1, c] == cell_type: open_sides.add('front')  # -Y
                        if r - 1 >= 0   and cell_map[r - 1, c] == cell_type: open_sides.add('back')   # +Y
                        if c + 1 < cols and cell_map[r, c + 1] == cell_type: open_sides.add('right')  # +X
                        if c - 1 >= 0   and cell_map[r, c - 1] == cell_type: open_sides.add('left')   # -X
                        cfg['PIT_OPEN_SIDES'] = open_sides

                    # 呼叫工廠：函數內部已處理好階梯的方向旋轉
                    cfg['_CURRENT_CELL_RC'] = (r, c)
                    cell_mesh, z_offset = builder_func(cell_size, cell_type, cfg)

                    if cell_mesh is not None:
                        # 計算該格子在世界座標系中的平面位置 (X, Y)。
                        # mesh 坐標系為 [0, full_size]，角點在原點；isaaclab 之後會自行 -size/2 置中。
                        x_pos = border_width + (c + 0.5) * cell_size
                        y_pos = border_width + (rows - 1 - r + 0.5) * cell_size

                        # 4. 高精度矩陣合體
                        # T_align: 修正局部 Box 中心點，讓底部或坑洞頂面對齊 Z=0
                        T_align = tm.transformations.translation_matrix([0, 0, z_offset])
                        # T_world: 踢到世界座標對應的格子中心
                        T_world = tm.transformations.translation_matrix([x_pos, y_pos, 0.0])

                        # 連乘合體 (從右往左作用：先對齊高度，再移到世界坐標)
                        T_final = T_world @ T_align

                        # 一發入魂，不累積誤差
                        cell_mesh.apply_transform(T_final)
                        all_meshes.append(cell_mesh)

        # 3b. 補上邊框地面：用 4 條地面薄片精準鋪滿 border ring，避免邊緣破洞。
        #     薄片頂面對齊 Z=0，與 build_ground 一致 (5mm 物理厚度)。
        def _ground_slab(cx, cy, w, l, h=0.005):
            slab = tm.creation.box(extents=[w, l, h])
            slab.apply_transform(tm.transformations.translation_matrix([cx, cy, -h / 2.0]))
            return slab
        bw, fs = border_width, full_size
        inner_lo, inner_hi = bw, fs - bw   # 內部區域邊界 [bw, fs-bw]
        inner_len = inner_hi - inner_lo
        all_meshes.extend([
            _ground_slab(fs / 2.0,  bw / 2.0,        fs, bw),            # 南 (y: 0..bw)
            _ground_slab(fs / 2.0,  fs - bw / 2.0,   fs, bw),            # 北 (y: fs-bw..fs)
            _ground_slab(bw / 2.0,  fs / 2.0,        bw, inner_len),     # 西 (x: 0..bw)
            _ground_slab(fs - bw / 2.0, fs / 2.0,    bw, inner_len),     # 東 (x: fs-bw..fs)
        ])

        # 5. Triangle Soup 終極合體與焊接
        if not all_meshes:
            final_terrain_mesh = tm.Trimesh()  # 返回空網格防止後續崩潰
        else:
            final_terrain_mesh = tm.util.concatenate(all_meshes)
            # 焊接重合頂點：trimesh 4.x 已移除 remove_duplicate_vertices，改用 merge_vertices。
            # digits_vertex=4 -> 量化到小數第 4 位 (0.1mm)，等價於原本的 1e-4 m 去重閾值。
            tm.tol.strict = False
            final_terrain_mesh.merge_vertices(digits_vertex=4)
            # 重新校準法線，確保 PhysX 物理碰撞面朝外
            final_terrain_mesh.fix_normals()

        if subterrain_cfg is not None:
            footprints = np.asarray(cfg.get('_PILLAR_FOOTPRINTS', []), dtype=np.float32)
            if footprints.size == 0:
                footprints = footprints.reshape(0, 6)
            setattr(subterrain_cfg, "_pillar_footprints", footprints)

        # 6. 依 isaaclab 契約回傳 (list[Trimesh], origin)。
        #    origin = subterrain 2D 中心 + 生成高度 (機器人在中心地面出生 -> z=0)。
        origin = np.array([0.5 * full_size, 0.5 * full_size, 0.0])
        return [final_terrain_mesh], origin

    return wrapper
