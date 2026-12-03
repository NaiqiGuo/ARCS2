import matplotlib.pyplot as plt
import numpy as np
import cv2
from matplotlib.widgets import Slider, Button
import sys
import os

# 添加当前目录到 sys.path 以便导入 main1
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# 临时屏蔽 plt.show 以免 main1.py 阻塞
original_show = plt.show
plt.show = lambda: None

try:
    import main1
finally:
    # 恢复 plt.show
    plt.show = original_show

def visualize_comparison(data):
    """
    可视化 Est, Int, IMU, Ground 四种结果的对比，并提供进度条
    """
    # 提取数据 (3, N)
    # 1. Est
    uarm_est = data.uarm_est
    farm_est = data.farm_est
    
    # 2. Int
    uarm_int = data.uarm_int
    farm_int = data.farm_int
    
    # 3. IMU
    uarm_imu = data.uarm_imu
    farm_imu = data.farm_imu
    
    # 4. Ground
    uarm_ground = data.uarm_ground
    farm_ground = data.farm_ground

    # Match Ground Truth (image timeline) to Est/Int/IMU (IMU timeline).
    # At 60 Hz IMU and 30 Hz images, one Ground frame is normally used for
    # about two consecutive IMU frames. Outside the Ground time range it is NaN.
    t_imu = np.asarray(data.t_imu_s)
    t_image = np.asarray(data.t_image_s)
    ground_offset = int(data.meta.get("ground_offset", 0))
    uarm_ground_aligned = np.full((3, uarm_est.shape[1]), np.nan)
    farm_ground_aligned = np.full((3, farm_est.shape[1]), np.nan)

    if len(t_image) > 0:
        image_indices = np.searchsorted(t_image, t_imu)
        image_indices = np.clip(image_indices, 0, len(t_image) - 1)
        previous_indices = np.maximum(image_indices - 1, 0)
        use_previous = (
            np.abs(t_imu - t_image[previous_indices])
            <= np.abs(t_image[image_indices] - t_imu)
        )
        image_indices[use_previous] = previous_indices[use_previous]
        ground_indices = image_indices + ground_offset
        valid = (
            (t_imu >= t_image[0])
            & (t_imu <= t_image[-1])
            & (ground_indices >= 0)
            & (ground_indices < uarm_ground.shape[1])
            & (ground_indices < farm_ground.shape[1])
        )
        imu_indices = np.flatnonzero(valid)
        matched_ground_indices = ground_indices[valid]
        uarm_ground_aligned[:, imu_indices] = uarm_ground[:, matched_ground_indices]
        farm_ground_aligned[:, imu_indices] = farm_ground[:, matched_ground_indices]

    # Keep only the common time interval where Ground Truth is available, so
    # all four methods have the same number of visualization frames.
    ground_available = (
        ~np.isnan(uarm_ground_aligned).any(axis=0)
        & ~np.isnan(farm_ground_aligned).any(axis=0)
    )
    common_indices = np.flatnonzero(ground_available)
    if len(common_indices) == 0:
        raise ValueError(
            "No overlapping IMU and Ground Truth timestamps were found. "
            "Check synchronization indices and ground_offset."
        )

    common_start = int(common_indices[0])
    common_end = int(common_indices[-1]) + 1
    print(
        f"Common visualization interval: IMU frames "
        f"{common_start} to {common_end - 1} "
        f"({common_end - common_start} frames)"
    )

    uarm_est = uarm_est[:, common_start:common_end]
    farm_est = farm_est[:, common_start:common_end]
    uarm_int = uarm_int[:, common_start:common_end]
    farm_int = farm_int[:, common_start:common_end]
    uarm_imu = uarm_imu[:, common_start:common_end]
    farm_imu = farm_imu[:, common_start:common_end]
    uarm_ground_aligned = uarm_ground_aligned[:, common_start:common_end]
    farm_ground_aligned = farm_ground_aligned[:, common_start:common_end]
    
    # 假设臂长
    L_uarm = 0.3
    L_farm = 0.25
    
    num_frames = uarm_est.shape[1]
    
    # 创建图形
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.25) # 为滑块留出空间
    
    # 设置坐标轴范围
    limit = 0.6
    ax.set_xlim([-limit, limit])
    ax.set_ylim([-limit, limit])
    ax.set_zlim([-limit, limit])
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Arm Pose Comparison: Est vs Int vs IMU vs Ground')
    
    # 初始化线条
    # 格式: (uarm_vec, farm_vec, color, label, style, offset)
    methods = [
        (uarm_est, farm_est, 'r', 'Est', '-', 0),
        (uarm_int, farm_int, 'b', 'Int', '--', 0),
        (uarm_imu, farm_imu, 'g', 'IMU', '-.', 0),
        (uarm_ground_aligned, farm_ground_aligned, 'k', 'Ground', ':', 0)
    ]
    
    lines = []
    for _, _, color, label, style, _ in methods:
        line, = ax.plot([], [], [], color=color, label=label, linestyle=style, marker='o', lw=2)
        lines.append(line)
        
    ax.legend()
    
    # 文本显示当前帧
    text = ax.text2D(0.05, 0.95, "", transform=ax.transAxes)

    def get_coords(uarm_vec, farm_vec, frame_idx):
        # 检查索引边界
        if frame_idx < 0 or frame_idx >= uarm_vec.shape[1]:
            return None, None, None
            
        # 检查 NaN (针对 Ground Truth)
        u = uarm_vec[:, frame_idx]
        f = farm_vec[:, frame_idx]
        if np.isnan(u).any() or np.isnan(f).any():
            return None, None, None
            
        shoulder = np.array([0, 0, 0])
        elbow = shoulder + u * L_uarm
        wrist = elbow + f * L_farm
        
        xs = [shoulder[0], elbow[0], wrist[0]]
        ys = [shoulder[1], elbow[1], wrist[1]]
        zs = [shoulder[2], elbow[2], wrist[2]]
        return xs, ys, zs

    def update(val):
        frame = int(slider.val)
        text.set_text(f"Frame: {frame}/{num_frames}")
        
        for i, (u_vec, f_vec, _, _, _, offset) in enumerate(methods):
            xs, ys, zs = get_coords(u_vec, f_vec, frame + offset)
            if xs is not None:
                lines[i].set_data(xs, ys)
                lines[i].set_3d_properties(zs)
            else:
                # 如果数据无效（如NaN），隐藏线条
                lines[i].set_data([], [])
                lines[i].set_3d_properties([])
                
        fig.canvas.draw_idle()

    # 添加滑块
    ax_slider = plt.axes([0.2, 0.1, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    slider = Slider(ax_slider, 'Frame', 0, num_frames - 1, valinit=0, valstep=1)
    slider.on_changed(update)
    
    # 初始化第一帧
    update(0)

    project_dir = data.meta.get("project_dir")
    if not project_dir:
        raise ValueError("Project directory is missing from main1.py output metadata.")
    visualization_dir = os.path.join(project_dir, "visualization")
    os.makedirs(visualization_dir, exist_ok=True)
    output_path = os.path.join(visualization_dir, "arm_pose_comparison.mp4")
    print(f"Saving 3D visualization video to: {output_path}")
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    output_fps = float(data.meta.get("hz_imu", 60))
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video file: {output_path}")

    try:
        for frame in range(num_frames):
            slider.set_val(frame)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            writer.write(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
    finally:
        writer.release()

    snapshot_frame = num_frames // 2
    slider.set_val(snapshot_frame)
    fig.canvas.draw()
    snapshot_path = os.path.join(visualization_dir, "arm_pose_comparison_snapshot.png")
    fig.savefig(snapshot_path, dpi=200, bbox_inches="tight")

    summary_path = os.path.join(visualization_dir, "visualize_3d_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as summary:
        summary.write("3D arm pose visualization summary\n")
        summary.write(f"Project directory: {project_dir}\n")
        summary.write(f"Body side: {data.meta.get('body_side', 'not recorded')}\n")
        summary.write(f"Original common IMU frame start: {common_start}\n")
        summary.write(f"Original common IMU frame end: {common_end - 1}\n")
        summary.write(f"Visualization frames: {num_frames}\n")
        summary.write(f"Output FPS: {output_fps}\n")
        summary.write(f"Video duration (seconds): {num_frames / output_fps:.3f}\n")
        summary.write(f"Snapshot visualization frame: {snapshot_frame}\n")
        summary.write(f"Video: {output_path}\n")
        summary.write(f"Snapshot: {snapshot_path}\n")

    print("Video saved successfully.")
    print(f"Snapshot and summary saved to: {visualization_dir}")
    
    plt.show()

if __name__ == "__main__":
    print("正在运行 main1.py 获取数据...")
    # 获取数据
    data = main1.main()
    
    if data is None:
        print("错误：未能获取数据。")
    else:
        visualize_comparison(data)
