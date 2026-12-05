import json, threading
from datetime import datetime
import cv2, numpy as np, pandas as pd, plotly.express as px
from PIL import Image
import streamlit as st, av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from detector import load_yolo_model, analyze_frame

st.set_page_config(page_title="SmartHSE Agent", layout="wide")


def init_session_data():
    if "inspections" not in st.session_state:
        st.session_state["inspections"] = []
    if "violations" not in st.session_state:
        st.session_state["violations"] = []
    if "review_history" not in st.session_state:
        st.session_state["review_history"] = []


def reset_session_data():
    for key in ["inspections", "violations", "review_history", "sig", "vids", "live_snap"]:
        if key in st.session_state:
            del st.session_state[key]
    init_session_data()


init_session_data()


@st.cache_resource
def get_model():
    return load_yolo_model("models/best.pt")


model = get_model()


def get_inspections_df():
    if not st.session_state["inspections"]:
        return pd.DataFrame(columns=["timestamp", "source_type", "site_id", "camera_id", "total_workers", "compliant_workers", "violations_count"])
    return pd.DataFrame(st.session_state["inspections"])


def get_violations_df():
    if not st.session_state["violations"]:
        return pd.DataFrame(columns=["violation_id", "timestamp", "site_id", "camera_id", "source_type", "violation_type", "confidence", "is_low_confidence", "status", "worker_name", "worker_id", "appeal_reason", "reviewed_by", "officer_notes"])
    return pd.DataFrame(st.session_state["violations"])


def get_review_history(violation_id):
    rows = [r for r in st.session_state["review_history"] if r["violation_id"] == violation_id]
    if not rows:
        return pd.DataFrame(columns=["timestamp", "reviewed_by", "decision", "notes"])
    return pd.DataFrame(rows)


def log_inspection(src_type, site_val, cam_val, total_w, comp_w, viol_c):
    st.session_state["inspections"].append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_type": src_type,
        "site_id": site_val,
        "camera_id": cam_val,
        "total_workers": int(total_w),
        "compliant_workers": int(comp_w),
        "violations_count": int(viol_c),
    })


def create_violation_record(vid, site_val, cam_val, src_type, v_type, conf, is_low_conf, det_j, orig_bgr, ann_bgr):
    st.session_state["violations"].append({
        "violation_id": vid,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "site_id": site_val,
        "camera_id": cam_val,
        "source_type": src_type,
        "violation_type": v_type,
        "confidence": float(conf),
        "is_low_confidence": bool(is_low_conf),
        "status": "Pending Verification",
        "detections": det_j,
        "original_img_bgr": orig_bgr.copy() if orig_bgr is not None else None,
        "annotated_img_bgr": ann_bgr.copy() if ann_bgr is not None else None,
        "appeal_evidence_bgr": None,
        "worker_name": "",
        "worker_id": "",
        "appeal_reason": "",
        "reviewed_by": "",
        "officer_notes": "",
    })


def submit_worker_appeal(vid, worker_name, worker_id, reason, ev_bgr):
    for v in st.session_state["violations"]:
        if v["violation_id"] == vid:
            v["worker_name"] = worker_name
            v["worker_id"] = worker_id
            v["appeal_reason"] = reason
            v["status"] = "Under Appeal Review"
            if ev_bgr is not None:
                v["appeal_evidence_bgr"] = ev_bgr.copy()
            break


def process_officer_decision(vid, decision, officer_name, notes):
    for v in st.session_state["violations"]:
        if v["violation_id"] == vid:
            v["status"] = decision
            v["reviewed_by"] = officer_name
            v["officer_notes"] = notes
            break
    st.session_state["review_history"].append({
        "violation_id": vid,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reviewed_by": officer_name,
        "decision": decision,
        "notes": notes,
    })


with st.sidebar:
    st.title("SmartHSE Agent")
    page = st.radio(
        "Navigation",
        [
            "Main Dashboard",
            "AI PPE Detection",
            "Violation Appeals (Saher)",
            "Violation History & Reports",
            "Safety & AI Analytics",
        ],
    )
    site_id = st.selectbox("Site ID", ["SITE-YANBU-01", "SITE-JUBAIL-02", "SITE-RIYADH-03"])
    camera_id = st.selectbox("Camera ID", ["CAM-GATE-A", "CAM-CRANE-02", "IPAD-MOBILE-01"])
    conf_threshold = st.slider("Confidence Threshold", 0.20, 0.90, 0.40, 0.05)
    review_threshold = st.slider("Low Confidence Review (<)", 0.45, 0.95, 0.65, 0.05)
    include_mask = st.checkbox("Enforce Safety Mask (NO-Mask)", value=False)
    st.divider()
    if st.button("Reset Demo Data", use_container_width=True):
        reset_session_data()
        st.rerun()

st.title("SmartHSE Agent -- Industrial PPE & Human-in-the-Loop Safety Platform")


def record_outcome(img_bgr, analysis, src_type):
    s = analysis["summary"]
    vlist = analysis["detected_violations"]
    log_inspection(src_type, site_id, camera_id, s["total_workers"], s["compliant_workers"], len(vlist))
    ids = []
    if vlist:
        base_vid = f"VIO-{datetime.now().strftime('%H%M%S')}-{len(st.session_state['violations']) + 1}"
        det_j = json.dumps(analysis["detections"])
        for i, v in enumerate(vlist):
            vid = base_vid if i == 0 else f"{base_vid}-{i+1}"
            create_violation_record(
                vid,
                site_id,
                camera_id,
                src_type,
                v["violation_type"],
                v["confidence"],
                v["is_low_confidence"],
                det_j,
                img_bgr,
                analysis["annotated_bgr"],
            )
            ids.append(vid)
    return ids


if page == "Main Dashboard":
    insp_df = get_inspections_df()
    viol_df = get_violations_df()
    tot_w = int(insp_df["total_workers"].sum()) if not insp_df.empty else 0
    comp_w = int(insp_df["compliant_workers"].sum()) if not insp_df.empty else 0
    act_v = viol_df[viol_df["status"] != "Dismissed (Appeal Approved)"] if not viol_df.empty else pd.DataFrame()
    pend_r = len(viol_df[viol_df["status"].isin(["Pending Verification", "Under Appeal Review"])]) if not viol_df.empty else 0
    rate = round((comp_w / tot_w) * 100, 1) if tot_w > 0 else 100.0
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Workers Scanned", tot_w)
    c2.metric("Compliant Workers", comp_w)
    c3.metric("Active Violations", len(act_v))
    c4.metric("Pending HSE Review", pend_r)
    c5.metric("Compliance %", f"{rate}%")
    if not act_v.empty:
        st.plotly_chart(
            px.bar(act_v["violation_type"].value_counts().reset_index(), x="violation_type", y="count", title="Violations by Type"),
            use_container_width=True,
        )
    if not viol_df.empty:
        st.subheader("Recent Violations")
        st.dataframe(viol_df[["violation_id", "timestamp", "violation_type", "confidence", "status"]].head(10), use_container_width=True, hide_index=True)

elif page == "AI PPE Detection":
    t1, t2, t3 = st.tabs(["Image Upload", "Live Camera (WebRTC)", "Snapshot Camera"])
    with t1:
        up = st.file_uploader("Upload worker photo", type=["jpg", "jpeg", "png", "webp"])
        if up:
            pil_i = Image.open(up).convert("RGB")
            bgr_i = cv2.cvtColor(np.array(pil_i), cv2.COLOR_RGB2BGR)
            res = analyze_frame(model, bgr_i, conf_threshold, review_threshold, include_mask)
            a, b = st.columns(2)
            a.image(pil_i, caption="Original", use_container_width=True)
            b.image(cv2.cvtColor(res["annotated_bgr"], cv2.COLOR_BGR2RGB), caption="AI Detection", use_container_width=True)
            sig = f"{up.name}_{up.size}_{conf_threshold}_{include_mask}"
            if st.session_state.get("sig") != sig:
                st.session_state["sig"] = sig
                st.session_state["vids"] = record_outcome(bgr_i, res, "Image Upload")
            vids = st.session_state.get("vids", [])
            if vids:
                st.warning("Violation logged (Pending Verification): " + ", ".join(vids))
            else:
                st.success("Compliant!")

    with t2:
        st.caption("Browser live camera stream via WebRTC (click START and allow camera permission).")

        class PPEVideoProcessor(VideoProcessorBase):
            def __init__(self):
                self.conf = conf_threshold
                self.rev = review_threshold
                self.mask = include_mask
                self.lock = threading.Lock()
                self.latest_img_bgr = None
                self.latest_res = None
                self.latest_summary = {"total_workers": 0, "compliant_workers": 0, "violations": 0}

            def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
                img_bgr = frame.to_ndarray(format="bgr24")
                res = analyze_frame(model, img_bgr, self.conf, self.rev, self.mask)
                with self.lock:
                    self.latest_img_bgr = img_bgr
                    self.latest_res = res
                    self.latest_summary = {
                        "total_workers": res["summary"]["total_workers"],
                        "compliant_workers": res["summary"]["compliant_workers"],
                        "violations": len(res["detected_violations"]),
                    }
                return av.VideoFrame.from_ndarray(res["annotated_bgr"], format="bgr24")

        rtc_cfg = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )
        ctx = webrtc_streamer(
            key="smarthse-live-cam",
            video_processor_factory=PPEVideoProcessor,
            rtc_configuration=rtc_cfg,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            with ctx.video_processor.lock:
                ctx.video_processor.conf = conf_threshold
                ctx.video_processor.rev = review_threshold
                ctx.video_processor.mask = include_mask
                s = dict(ctx.video_processor.latest_summary)
                snap_bgr = ctx.video_processor.latest_img_bgr
                snap_res = ctx.video_processor.latest_res

            if snap_bgr is not None and snap_res is not None:
                st.session_state["live_snap"] = (snap_bgr.copy(), snap_res)

            st.info(
                f"Workers: {s['total_workers']} | Compliant: {s['compliant_workers']} | Violations in frame: {s['violations']}"
            )

            if st.button("Log Current Live Frame"):
                saved = st.session_state.get("live_snap")
                if saved is not None:
                    vids = record_outcome(saved[0], saved[1], "Live Camera")
                    if vids:
                        st.warning("Violation logged: " + ", ".join(vids))
                    else:
                        st.success("Compliant inspection logged!")
                else:
                    st.warning("No frame captured yet. Wait 1 second and try again.")

    with t3:
        snap = st.camera_input("Take photo")
        if snap:
            pil_s = Image.open(snap).convert("RGB")
            bgr_s = cv2.cvtColor(np.array(pil_s), cv2.COLOR_RGB2BGR)
            r = analyze_frame(model, bgr_s, conf_threshold, review_threshold, include_mask)
            st.image(cv2.cvtColor(r["annotated_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            vids = record_outcome(bgr_s, r, "Snapshot")
            if vids:
                st.warning("Violation logged: " + ", ".join(vids))

elif page == "Violation Appeals (Saher)":
    viol_df = get_violations_df()
    if viol_df.empty:
        st.info("No violations yet.")
    else:
        rt1, rt2 = st.tabs(["Worker Objection Portal", "HSE Officer Review Console"])
        with rt1:
            elig = viol_df[viol_df["status"].isin(["Pending Verification", "Additional Evidence Requested"])]
            if elig.empty:
                st.info("No violations eligible for appeal.")
            else:
                vid = st.selectbox("Select Violation ID", elig["violation_id"].tolist())
                rec = next(x for x in st.session_state["violations"] if x["violation_id"] == vid)
                if rec["annotated_img_bgr"] is not None:
                    st.image(cv2.cvtColor(rec["annotated_img_bgr"], cv2.COLOR_BGR2RGB), width=400)
                with st.form("app_form"):
                    wn = st.text_input("Worker Name")
                    wi = st.text_input("Worker ID")
                    rs = st.text_area("Objection Reason")
                    ev = st.file_uploader("Counter-Evidence Photo", type=["jpg", "jpeg", "png"])
                    if st.form_submit_button("Submit Appeal"):
                        ev_bgr = None
                        if ev:
                            ev_pil = Image.open(ev).convert("RGB")
                            ev_bgr = cv2.cvtColor(np.array(ev_pil), cv2.COLOR_RGB2BGR)
                        submit_worker_appeal(vid, wn, wi, rs, ev_bgr)
                        st.success("Appeal submitted!")
                        st.rerun()
        with rt2:
            st_f = st.selectbox("Status Filter", ["All", "Pending Verification", "Under Appeal Review", "Confirmed Violation", "Dismissed (Appeal Approved)"])
            fdf = viol_df if st_f == "All" else viol_df[viol_df["status"] == st_f]
            if not fdf.empty:
                rvid = st.selectbox("Select Case", fdf["violation_id"].tolist())
                c = fdf[fdf["violation_id"] == rvid].iloc[0]
                rec = next(x for x in st.session_state["violations"] if x["violation_id"] == rvid)
                has_ev = rec["appeal_evidence_bgr"] is not None
                cols = st.columns(3 if has_ev else 2)
                if rec["original_img_bgr"] is not None:
                    cols[0].image(cv2.cvtColor(rec["original_img_bgr"], cv2.COLOR_BGR2RGB), caption="Original")
                if rec["annotated_img_bgr"] is not None:
                    cols[1].image(cv2.cvtColor(rec["annotated_img_bgr"], cv2.COLOR_BGR2RGB), caption="AI Annotated")
                if has_ev:
                    cols[2].image(cv2.cvtColor(rec["appeal_evidence_bgr"], cv2.COLOR_BGR2RGB), caption="Worker Evidence")
                st.write(f"Type: {c['violation_type']} | Conf: {c['confidence']*100:.1f}% | Status: {c['status']}")
                if c["worker_name"]:
                    st.info(f"Appeal by {c['worker_name']} ({c['worker_id']}): {c['appeal_reason']}")
                with st.form("off_form"):
                    on = st.text_input("Officer Name", value="Eng. Sarah")
                    dec = st.radio("Decision", ["Dismissed (Appeal Approved)", "Confirmed Violation", "Additional Evidence Requested"])
                    nts = st.text_area("Officer Notes")
                    if st.form_submit_button("Save Decision"):
                        process_officer_decision(rvid, dec, on, nts)
                        st.success("Saved!")
                        st.rerun()
                st.dataframe(get_review_history(rvid), use_container_width=True, hide_index=True)

elif page == "Violation History & Reports":
    viol_df = get_violations_df()
    if not viol_df.empty:
        export_cols = [col for col in ["violation_id", "timestamp", "site_id", "camera_id", "violation_type", "confidence", "status", "worker_name", "reviewed_by"] if col in viol_df.columns]
        st.dataframe(viol_df[export_cols], use_container_width=True, hide_index=True)
        st.download_button("Download CSV Report", viol_df[export_cols].to_csv(index=False).encode("utf-8"), "SmartHSE_Report.csv", "text/csv")

elif page == "Safety & AI Analytics":
    viol_df = get_violations_df()
    insp_df = get_inspections_df()
    if not viol_df.empty:
        conf_c = len(viol_df[viol_df["status"] == "Confirmed Violation"])
        dism_c = len(viol_df[viol_df["status"] == "Dismissed (Appeal Approved)"])
        fpr = round((dism_c / (conf_c + dism_c)) * 100, 1) if (conf_c + dism_c) > 0 else 0.0
        st.metric("AI False Positive Rate", f"{fpr}%")
        st.plotly_chart(px.pie(viol_df["status"].value_counts().reset_index(), names="status", values="count", title="Adjudication Status"), use_container_width=True)
    if not insp_df.empty:
        st.dataframe(insp_df, use_container_width=True, hide_index=True)
