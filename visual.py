import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import os
import PIL.Image as Image
import matplotlib.animation as animation
import imageio.v2 as imageio

H36M_connectivity_dict = [
    [16, 17, 1], [17, 18, 1], [18, 19, 1], [19, 21, 1], [20, 22, 1],
    [0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 4, 0], [4, 5, 0],
    [14, 15, 0], [13, 14, 0], [12, 13, 0], [11, 12, 0],
    [0, 6, 1], [6, 7, 1], [7, 8, 1], [8, 9, 1], [9, 10, 1],
    [24, 25, 0], [25, 26, 0], [26, 27, 0], [27, 29, 0], [28, 30, 0]
]

H36M_connectivity_truth = [
    [16, 17, 3], [17, 18, 3], [18, 19, 3], [19, 21, 3], [20, 22, 3],
    [0, 1, 3], [1, 2, 3], [2, 3, 3], [3, 4, 3], [4, 5, 3],
    [14, 15, 3], [13, 14, 3], [12, 13, 3], [11, 12, 3],
    [0, 6, 3], [6, 7, 3], [7, 8, 3], [8, 9, 3], [9, 10, 3],
    [24, 25, 3], [25, 26, 3], [26, 27, 3], [27, 29, 3], [28, 30, 3]
]

CMU_connectivity_dict = [[29, 30, 0], [30, 31, 0], [31, 32, 0], [33, 34, 0], [34, 35, 0], [36, 37, 0],  # 左臂
                         [7, 8, 0], [8, 9, 0], [9, 10, 0], [10, 11, 0], [11, 12, 0],  # 左腿
                         [19, 18, 0], [18, 17, 0], [17, 16, 0], [15, 14, 0], [14, 13, 0],  # 躯干
                         [1, 2, 1], [2, 3, 1], [3, 4, 1], [4, 5, 1], [5, 6, 1],  # 右腿
                         [20, 21, 1], [21, 22, 1], [22, 23, 1], [24, 25, 1], [25, 26, 1], [27, 28, 1],  # 右臂
                         ]

CMU_connectivity_truth = [pair[:-1] + [3] for pair in CMU_connectivity_dict]

DPW_connectivity_dict = [
    [9, 13, 1], [13, 16, 1], [16, 18, 1], [18, 22, 1],
    [3, 1, 1], [1, 4, 1], [4, 7, 1], [7, 10, 1],
    [15, 12, 0], [12, 9, 0], [9, 6, 0], [6, 3, 0],
    [3, 2, 0], [2, 5, 0], [5, 8, 0], [8, 11, 0],
    [9, 14, 0], [14, 17, 0], [17, 21, 0], [21, 23, 0]
]

DPW_connectivity_truth = [pair[:-1] + [3] for pair in DPW_connectivity_dict]


def draw3Dpose(human, pose_3d, ax, lcolor="#3498db", rcolor="#e74c3c", gcolor="#808080", add_labels=False):
    for i in human:
        x, y, z = [np.array([pose_3d[i[0], j], pose_3d[i[1], j]]) for j in range(3)]
        ax.plot(
            x,
            y,
            z,
            lw=2,
            c=lcolor if i[2] == 1 else rcolor if i[2] == 0 else gcolor
        )

    RADIUS = 800

    # 注意：这里默认 H3.6M 使用 11 号关节作为中心。
    # 如果 CMU 或 3DPW 中 11 号关节不合适，可以改成 0 或其他根节点。
    root_id = 11 if pose_3d.shape[0] > 11 else 0

    xroot, yroot, zroot = pose_3d[root_id, 0], pose_3d[root_id, 1], pose_3d[root_id, 2]

    ax.set_xlim3d([-RADIUS + xroot, RADIUS + xroot])
    ax.set_zlim3d([-RADIUS + zroot, RADIUS + zroot])
    ax.set_ylim3d([-RADIUS + yroot, RADIUS + yroot])

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def transPNG(img):
    """
    图片背景透明化：白色背景转透明
    """
    img = img.convert("RGBA")
    datas = img.getdata()
    newData = []

    for item in datas:
        if item[0] > 230 and item[1] > 230 and item[2] > 230:
            newData.append((255, 255, 255, 0))
        else:
            newData.append(item)

    img.putdata(newData)
    return img


def transPNGbw(img):
    """
    黑色背景转透明
    """
    img = img.convert("RGBA")
    datas = img.getdata()
    newData = []

    for item in datas:
        if item[0] < 25 and item[1] < 25 and item[2] < 25:
            newData.append((255, 255, 255, 0))
        else:
            newData.append(item)

    img.putdata(newData)
    return img


def image_compose(
        IMAGES_PATH,
        IMAGE_SIZE,
        IMAGE_COLUMN,
        IMAGE_ROW,
        IMAGE_SAVE_PATH,
        LEFT_DIST,
        RIGHT_DIST,
        UPPER_DIST,
        LOWER_DIST,
        OVERLOP
):
    """
    将多帧 PNG 横向拼接为一张静态图
    """
    if os.path.exists(IMAGE_SAVE_PATH):
        os.remove(IMAGE_SAVE_PATH)

    aft_image = Image.new(
        "RGB",
        (
            IMAGE_COLUMN * (IMAGE_SIZE[0] - LEFT_DIST - RIGHT_DIST) - OVERLOP * (IMAGE_COLUMN - 1),
            IMAGE_ROW * (IMAGE_SIZE[1] - UPPER_DIST - LOWER_DIST)
        ),
        color=(255, 255, 255)
    )

    file_list = os.listdir(IMAGES_PATH)
    file_list = [f for f in file_list if f.endswith(".png")]
    file_list.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))

    for y in range(1, IMAGE_ROW + 1):
        for x in range(1, IMAGE_COLUMN + 1):
            idx = IMAGE_COLUMN * (y - 1) + x - 1

            if idx >= len(file_list):
                continue

            from_image = Image.open(os.path.join(IMAGES_PATH, file_list[idx]))
            from_image = from_image.resize(
                (IMAGE_SIZE[0], IMAGE_SIZE[1]),
                Image.Resampling.LANCZOS
            ).crop(
                (
                    LEFT_DIST,
                    UPPER_DIST,
                    IMAGE_SIZE[0] - RIGHT_DIST,
                    IMAGE_SIZE[1] - LOWER_DIST
                )
            )

            from_image = transPNG(from_image)
            r, g, b, a = from_image.split()

            aft_image.paste(
                from_image,
                (
                    (x - 1) * (IMAGE_SIZE[0] - LEFT_DIST - RIGHT_DIST - OVERLOP),
                    (y - 1) * (IMAGE_SIZE[1] - UPPER_DIST - LOWER_DIST)
                ),
                mask=a
            )

    aft_image.save(IMAGE_SAVE_PATH)


def make_video_from_pngs(img_dir, save_video_path, fps=10):
    """
    根据逐帧 PNG 生成 MP4 视频

    img_dir: 存放逐帧 png 的文件夹
    save_video_path: mp4 保存路径
    fps: 视频帧率
    """
    frame_files = [
        f for f in os.listdir(img_dir)
        if f.endswith(".png")
    ]

    frame_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))

    if len(frame_files) == 0:
        print("No frames found in:", img_dir)
        return

    os.makedirs(os.path.dirname(save_video_path), exist_ok=True)

    with imageio.get_writer(save_video_path, fps=fps, codec="libx264") as writer:
        for f in frame_files:
            frame_path = os.path.join(img_dir, f)
            img = imageio.imread(frame_path)

            # 确保是 RGB 三通道，避免部分 PNG 是 RGBA 导致视频写入异常
            if img.ndim == 2:
                img = np.stack([img, img, img], axis=-1)

            if img.shape[-1] == 4:
                img = img[:, :, :3]

            writer.append_data(img)

    print("MP4 Saving to:", save_video_path)


def smooth(src, sample_len=20, kernel_size=0):
    """
    src: [bs, T, J, 3] 或类似格式
    """
    src_data = src[:, -sample_len:, :].copy()
    smooth_data = src_data.copy()

    for i in range(kernel_size, sample_len):
        smooth_data[:, i] = np.mean(src_data[:, kernel_size:i + 1], axis=1)

    return smooth_data


if __name__ == "__main__":

    # =========================
    # 路径配置
    # =========================
    path_npy = "./point_npy/DPW"

    # 保存逐帧 PNG
    path_img = "./image/img/DPW"

    # 保存横向拼接静态图
    path_gif = "./image/gif/DPW"

    # 新增：单独保存 MP4 视频
    path_mp4 = "./image/mp4/DPW"

    os.makedirs(path_img, exist_ok=True)
    os.makedirs(path_gif, exist_ok=True)
    os.makedirs(path_mp4, exist_ok=True)

    files = os.listdir(path_npy)

    for file in files:

        new_path_npy = os.path.join(path_npy, file)

        # 只处理文件夹
        if not os.path.isdir(new_path_npy):
            continue

        # 根据文件夹名称选择骨架连接关系
        if file == "predict_npy":
            human1 = DPW_connectivity_dict

        elif file == "truth_npy":
            human1 = DPW_connectivity_truth
        else:
            print("Skip unknown folder:", file)
            continue

        new_files = os.listdir(new_path_npy)
        print("Processing folder:", new_path_npy)
        print("Files:", new_files)

        # PNG 帧目录
        new_path_img = os.path.join(path_img, file)

        # 拼接图目录
        new_path_gif = os.path.join(path_gif, file)

        # MP4 视频目录
        new_path_mp4 = os.path.join(path_mp4, file)

        os.makedirs(new_path_img, exist_ok=True)
        os.makedirs(new_path_gif, exist_ok=True)
        os.makedirs(new_path_mp4, exist_ok=True)

        for new_file in new_files:

            if not new_file.endswith(".npy"):
                continue

            name_path = os.path.basename(new_file)
            name = os.path.splitext(name_path)[0]

            npy_file_path = os.path.join(new_path_npy, name_path)
            specific_3d_skeleton = np.load(npy_file_path, allow_pickle=True)

            print("Loading:", npy_file_path)
            print("Shape:", specific_3d_skeleton.shape)

            # 每个动作的 PNG 帧目录
            image = os.path.join(new_path_img, name)

            # 每个动作的拼接图目录
            gif = os.path.join(new_path_gif, name)

            # 每个动作的 MP4 目录
            mp4 = os.path.join(new_path_mp4, name)

            os.makedirs(image, exist_ok=True)
            os.makedirs(gif, exist_ok=True)
            os.makedirs(mp4, exist_ok=True)

            # =========================
            # 1. 逐帧保存 PNG
            # =========================
            for i in range(specific_3d_skeleton.shape[0]):
                img_path = os.path.join(image, "batch_" + str(i))
                os.makedirs(img_path, exist_ok=True)

                for j in range(specific_3d_skeleton.shape[1]):
                    if j < 10:
                        human = DPW_connectivity_truth
                    else:
                        human = human1

                    fig = plt.figure()
                    ax = fig.add_subplot(111, projection="3d")

                    ax.view_init(elev=45, azim=45)

                    pose = specific_3d_skeleton[i][j].copy()

                    # 原代码中的坐标轴交换
                    pose = pose[:, [0, 2, 1]]

                    draw3Dpose(human, pose, ax)

                    plt.axis("off")

                    save_frame_path = os.path.join(
                        img_path,
                        name + "_" + str(j) + ".png"
                    )

                    plt.savefig(
                        save_frame_path,
                        bbox_inches="tight",
                        pad_inches=0.0,
                        dpi=120
                    )

                    plt.close(fig)

                print("PNG frames Saving to:", img_path)

            # =========================
            # 2. 生成横向拼接静态图 + MP4 视频
            # =========================
            for i in range(specific_3d_skeleton.shape[0]):
                # 读取逐帧 PNG 的目录
                open_path = os.path.join(image, "batch_" + str(i))

                # 保存拼接静态图
                save_path = os.path.join(gif, "batch_" + str(i))
                os.makedirs(save_path, exist_ok=True)

                # 保存 MP4 视频
                save_mp4_path = os.path.join(mp4, "batch_" + str(i))
                os.makedirs(save_mp4_path, exist_ok=True)

                size = [640, 480]
                column = specific_3d_skeleton.shape[1]
                row = 1

                save_png = os.path.join(save_path, name + ".png")

                # MP4 单独保存到 mp4_H3.6/cmu/...
                save_video = os.path.join(save_mp4_path, name + ".mp4")

                right_dist = 180
                left_dist = 200
                # # h36m
                # upper_dist = 100
                # lower_dist = 100
                # overlap = 50

                # 3DPW
                upper_dist = 50
                lower_dist = 150
                overlap = 50

                # # CMU
                # left_dist = 100
                # upper_dist = 0
                # lower_dist = 150
                # overlap = 50

                # 原来的横向拼接图
                image_compose(
                    open_path,
                    size,
                    column,
                    row,
                    save_png,
                    left_dist,
                    right_dist,
                    upper_dist,
                    lower_dist,
                    overlap
                )

                print("Splicing diagram Saving to:", save_png)

                # 新增：生成 MP4
                make_video_from_pngs(
                    img_dir=open_path,
                    save_video_path=save_video,
                    fps=10
                )