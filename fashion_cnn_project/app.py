import random
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

import config
from predict import MultiTaskFashionClassifier
from utils import load_json

st.set_page_config(
    page_title="Multi-Task Fashion CNN",
    page_icon="👕",
    layout="wide",
)


@st.cache_resource
def load_classifier(model_mtime: float) -> MultiTaskFashionClassifier:
    # model_mtime giúp tự động nạp lại checkpoint mới mỗi khi train lại
    return MultiTaskFashionClassifier()


@st.cache_data
def load_test_split(csv_path: str, csv_mtime: float) -> pd.DataFrame:
    return pd.read_csv(csv_path, encoding="utf-8")


def render_task_cards(results: dict, tasks: list[str]) -> None:
    cols = st.columns(len(tasks))
    for col, task in zip(cols, tasks):
        display_name = config.TASK_DISPLAY_NAMES.get(task, task)
        top = results[task]["top_prediction"]
        col.metric(
            label=display_name,
            value=top["label"],
            delta=f"{top['confidence'] * 100:.1f}%",
        )


def render_task_prob_grid(results: dict, tasks: list[str]) -> None:
    st.markdown("#### Phân bố xác suất Top-K theo từng nhánh")
    for row_start in range(0, len(tasks), 2):
        cols = st.columns(2)
        for col, task in zip(cols, tasks[row_start : row_start + 2]):
            display_name = config.TASK_DISPLAY_NAMES.get(task, task)
            with col:
                st.markdown(f"**{display_name} (`{task}`)**")
                for rank, item in enumerate(results[task]["predictions"], start=1):
                    prob = min(1.0, max(0.0, item["confidence"]))
                    c1, c2, c3 = st.columns([3.5, 4.5, 1.5])
                    c1.write(f"**{rank}. {item['label']}**" if rank == 1 else f"{rank}. {item['label']}")
                    c2.progress(prob)
                    c3.write(f"{prob * 100:.1f}%")


def render_preprocessing_summary(info: dict) -> str:
    steps = []
    if info["composited_alpha"]:
        steps.append("Ghép nền trắng")
    if info["padded_to_square"]:
        steps.append("Đệm vuông giữ tỷ lệ")
    steps.append(f"Resize {info['target_size'][0]}×{info['target_size'][1]} RGB")
    return " | ".join(steps)


def main() -> None:
    st.title("👕 Nhận dạng & phân loại đa thuộc tính trang phục (Multi-Task CNN)")
    st.caption(
        "Môn Nhận dạng mẫu | Dataset: Fashion Product Images | "
        "1 Backbone CNN -> 4 nhánh song song: Loại, Màu sắc, Giới tính, Mùa + Grad-CAM"
    )

    if not config.MODEL_PATH.is_file():
        st.error(f"Chưa tìm thấy checkpoint mô hình tại `{config.MODEL_PATH}`.")
        st.code(
            "python train.py\npython evaluate.py\nstreamlit run app.py",
            language="powershell",
        )
        st.stop()

    classifier = load_classifier(config.MODEL_PATH.stat().st_mtime)

    if classifier.is_subset:
        st.warning(
            "Mô hình đang nạp được huấn luyện từ tập con (`--max-samples`). "
            "Hãy chạy `python train.py` (không kèm `--max-samples`) để đạt độ chính xác đầy đủ cho báo cáo."
        )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Thông tin mô hình")
        st.metric("Avg Val Accuracy (4 nhánh)", f"{classifier.val_avg_acc * 100:.2f}%")
        st.caption(
            f"Backbone: **{classifier.backbone}** | "
            f"Ảnh: **{classifier.img_size}×{classifier.img_size}** | "
            f"Epoch tốt nhất: **{classifier.best_epoch}**"
        )
        st.caption(f"Thiết bị suy luận: **{classifier.device}**")

        for task in classifier.tasks:
            acc = classifier.val_accs.get(task, 0.0)
            st.write(f"- {config.TASK_DISPLAY_NAMES.get(task, task)}: **{acc * 100:.1f}%**")

        st.divider()
        st.subheader("Tùy chọn Demo")
        pad_to_square = st.toggle("Đệm vuông giữ nguyên tỷ lệ ảnh", value=True)
        show_gradcam = st.toggle("Hiển thị bản đồ nhiệt Grad-CAM", value=True)
        gradcam_task = st.selectbox(
            "Nhánh cần giải thích Grad-CAM:",
            options=classifier.tasks,
            format_func=lambda t: f"{config.TASK_DISPLAY_NAMES.get(t, t)} ({t})",
            disabled=not show_gradcam,
        )
        top_k = st.slider("Số nhãn hiển thị (Top-K)", min_value=2, max_value=8, value=5)

    tab_upload, tab_sample, tab_report = st.tabs(
        [
            "🖼️ Dự đoán ảnh thực tế",
            "🧪 Thử nghiệm trên tập Test",
            "📊 Báo cáo đánh giá mô hình",
        ]
    )

    # ---------------- TAB 1: UPLOAD ẢNH THỰC TẾ ----------------
    with tab_upload:
        st.write(
            "Tải lên ảnh chụp sản phẩm trang phục (khuyến nghị ảnh sản phẩm **nền sáng đơn sắc** "
            "hoặc ảnh PNG đã tách nền để cho kết quả chính xác nhất)."
        )
        uploaded_file = st.file_uploader(
            "Chọn ảnh (JPG, JPEG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded_file is not None:
            try:
                with Image.open(uploaded_file) as f:
                    pil_img = f.copy()
            except Exception as exc:
                st.error(f"Không thể đọc file ảnh: {exc}")
                st.stop()

            output = classifier.predict_image(
                pil_img, top_k=top_k, pad_to_square=pad_to_square
            )
            render_task_cards(output["results"], classifier.tasks)

            cols = st.columns(3 if show_gradcam else 2)
            with cols[0]:
                orig_w, orig_h = output["preprocess_info"]["original_size"]
                st.image(pil_img, caption=f"Ảnh gốc ({orig_w}×{orig_h})", width=260)
            with cols[1]:
                st.image(
                    output["processed_image"],
                    caption=f"Đầu vào CNN ({render_preprocessing_summary(output['preprocess_info'])})",
                    width=260,
                )
            if show_gradcam:
                top_idx = output["results"][gradcam_task]["top_prediction"]["index"]
                cam_img, _, cam_label = classifier.compute_gradcam(
                    pil_img,
                    task=gradcam_task,
                    target_class=top_idx,
                    pad_to_square=pad_to_square,
                )
                with cols[2]:
                    display_t = config.TASK_DISPLAY_NAMES.get(gradcam_task, gradcam_task)
                    st.image(
                        cam_img,
                        caption=f"Grad-CAM [{display_t}: {cam_label}]",
                        width=260,
                    )

            st.divider()
            render_task_prob_grid(output["results"], classifier.tasks)

    # ---------------- TAB 2: MẪU TỪ TẬP TEST CỐ ĐỊNH ----------------
    with tab_sample:
        if not config.TEST_SPLIT_CSV.is_file():
            st.info(
                f"Chưa tìm thấy `{config.TEST_SPLIT_CSV}`. "
                "Vui lòng chạy `python train.py` trước."
            )
        else:
            test_df = load_test_split(
                str(config.TEST_SPLIT_CSV), config.TEST_SPLIT_CSV.stat().st_mtime
            )
            article_options = ["Ngẫu nhiên (tất cả loại)"] + sorted(
                test_df["articleType"].unique().tolist()
            )

            col_sel, col_btn = st.columns([3, 1])
            with col_sel:
                selected_art = st.selectbox("Lọc theo loại trang phục:", article_options)
            with col_btn:
                st.write("")
                pick_new = st.button("🎲 Lấy mẫu mới")

            def pick_row_idx(choice: str) -> int:
                if choice == article_options[0]:
                    return random.randrange(len(test_df))
                candidates = test_df.index[test_df["articleType"] == choice].tolist()
                return random.choice(candidates)

            if (
                "test_row_idx" not in st.session_state
                or st.session_state.get("last_art_filter") != selected_art
                or st.session_state["test_row_idx"] >= len(test_df)
                or pick_new
            ):
                st.session_state["test_row_idx"] = pick_row_idx(selected_art)
                st.session_state["last_art_filter"] = selected_art

            row = test_df.iloc[st.session_state["test_row_idx"]]
            img_path = Path(str(row["image_path"]))

            if not img_path.is_file():
                st.error(f"Không tìm thấy ảnh test trên ổ đĩa: `{img_path}`")
            else:
                with Image.open(img_path) as f:
                    raw_img = f.convert("RGB").copy()

                output = classifier.predict_image(
                    raw_img, top_k=top_k, pad_to_square=pad_to_square
                )

                # Bảng đối chiếu nhãn thật vs dự đoán cả 4 nhánh
                compare_rows = []
                n_correct = 0
                for task in classifier.tasks:
                    true_lbl = str(row[task])
                    pred_top = output["results"][task]["top_prediction"]
                    is_ok = pred_top["label"] == true_lbl
                    if is_ok:
                        n_correct += 1
                    compare_rows.append(
                        {
                            "Nhiệm vụ": f"{config.TASK_DISPLAY_NAMES.get(task, task)} ({task})",
                            "Nhãn thật": true_lbl,
                            "Dự đoán": pred_top["label"],
                            "Độ tin cậy (%)": round(pred_top["confidence"] * 100, 2),
                            "Kết quả": "✅ Đúng" if is_ok else "❌ Sai",
                        }
                    )

                if n_correct == len(classifier.tasks):
                    st.success(f"Chính xác cả {n_correct}/{len(classifier.tasks)} thuộc tính! (ID ảnh: {row['id']})")
                else:
                    st.warning(f"Đúng {n_correct}/{len(classifier.tasks)} thuộc tính. (ID ảnh: {row['id']})")

                cols = st.columns(2 if show_gradcam else 1)
                with cols[0]:
                    st.image(raw_img, caption=f"Ảnh tập Test: {img_path.name}", width=260)
                if show_gradcam:
                    top_idx = output["results"][gradcam_task]["top_prediction"]["index"]
                    cam_img, _, cam_label = classifier.compute_gradcam(
                        raw_img,
                        task=gradcam_task,
                        target_class=top_idx,
                        pad_to_square=pad_to_square,
                    )
                    with cols[1]:
                        display_t = config.TASK_DISPLAY_NAMES.get(gradcam_task, gradcam_task)
                        st.image(
                            cam_img,
                            caption=f"Grad-CAM [{display_t}: {cam_label}]",
                            width=260,
                        )

                st.dataframe(compare_rows, hide_index=True)
                render_task_prob_grid(output["results"], classifier.tasks)

    # ---------------- TAB 3: BÁO CÁO ĐÁNH GIÁ ----------------
    with tab_report:
        if not config.REPORT_PATH.is_file():
            st.info(
                "Chưa có báo cáo đánh giá trên tập Test. "
                "Hãy chạy lệnh `python evaluate.py` trong terminal."
            )
        else:
            report = load_json(config.REPORT_PATH)
            st.caption(
                f"Đánh giá trên **{report['num_test_samples']}** ảnh Test độc lập | "
                f"Backbone: **{report['backbone']}** | Best Epoch: **{report['best_epoch']}**"
            )

            summary_cols = st.columns(len(report["tasks"]) + 1)
            summary_cols[0].metric(
                "Avg Test Acc", f"{report['avg_test_accuracy'] * 100:.2f}%"
            )
            for col, (task, stats) in zip(summary_cols[1:], report["tasks"].items()):
                col.metric(
                    label=stats["display_name"],
                    value=f"{stats['accuracy'] * 100:.2f}%",
                    delta=f"Macro F1: {stats['macro_f1'] * 100:.1f}%",
                )

            if config.CURVES_PATH.is_file():
                st.subheader("Đường cong huấn luyện (Loss & Val Accuracy)")
                st.image(str(config.CURVES_PATH))

            st.subheader("Chi tiết từng nhiệm vụ & Ma trận nhầm lẫn")
            task_keys = list(report["tasks"].keys())
            chosen_task = st.selectbox(
                "Chọn nhiệm vụ muốn xem chi tiết:",
                options=task_keys,
                format_func=lambda t: f"{report['tasks'][t]['display_name']} ({t})",
            )
            chosen_stats = report["tasks"][chosen_task]

            table_rows = [
                {
                    "ID": r["id"],
                    "Nhãn": r["label"],
                    "Precision (%)": round(r["precision"] * 100, 2),
                    "Recall (%)": round(r["recall"] * 100, 2),
                    "F1-Score (%)": round(r["f1_score"] * 100, 2),
                    "Support": r["support"],
                }
                for r in chosen_stats["per_class"]
            ]
            st.dataframe(table_rows, hide_index=True)

            if chosen_stats["top_confused_pairs"]:
                st.markdown("**Top các cặp lớp dễ nhầm lẫn nhất:**")
                pair_rows = [
                    {
                        "Nhãn thật": p["true_label"],
                        "Dự đoán nhầm thành": p["pred_label"],
                        "Số lần nhầm": p["count"],
                    }
                    for p in chosen_stats["top_confused_pairs"]
                ]
                st.dataframe(pair_rows, hide_index=True)

            cm_file = config.ARTIFACTS_DIR / chosen_stats["cm_path"]
            if cm_file.is_file():
                st.image(str(cm_file))


if __name__ == "__main__":
    main()
