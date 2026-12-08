"""Human pairwise VAD annotation website with a separate management view."""
import hmac
from functools import wraps
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory, session
from config import Config
from services.annotation_service import AnnotationService
from services.subtitle_service import SubtitleService

# Only task/interaction fields reach annotators. Scores, reliability and offline
# diagnostics remain in the separate management view to avoid judgment bias.
PUBLIC_FIELDS = {"state","task_id","video1","video2","video1_url","video2_url","lock_expires_at",
    "is_burn_in","is_complete","is_waiting","message","retry_after_seconds","dimension","pool_type",
    "annotator_total_annotations","annotator_completed_tasks","annotator_pool_progress"}

def public_payload(payload):
    result = {k:v for k,v in payload.items() if k in PUBLIC_FIELDS}
    if payload.get("burn_in_feedback"):
        result["burn_in_feedback"] = {k:v for k,v in payload["burn_in_feedback"].items() if k in ("passed","correct_answer")}
    return result

def create_app(annotation_service=None,trueskill_mgr=None,testing=False):
    app = Flask(__name__)
    app.secret_key = Config.SECRET_KEY
    app.config.update(TESTING=testing,PERMANENT_SESSION_LIFETIME=Config.SESSION_TIMEOUT)
    service = annotation_service or AnnotationService()
    if trueskill_mgr is None:
        from trueskill_manager import TrueSkillManager
        trueskill_mgr = TrueSkillManager()
    def state():
        keys=("annotator_id","annotator_pk","dimension","pool_type","emotion_track")
        return dict(session) if all(k in session for k in keys) else None
    # Private study records and exports require a separate management credential.
    def admin_required(fn):
        @wraps(fn)
        def wrapped(*args,**kwargs):
            auth=request.authorization
            if not Config.ADMIN_PASSWORD or not auth or auth.username!="admin" or not hmac.compare_digest(auth.password or "",Config.ADMIN_PASSWORD):
                return "Management authentication required",401,{"WWW-Authenticate":'Basic realm="VAD management"'}
            return fn(*args,**kwargs)
        return wrapped
    def selected_pool():
        pool=request.args.get("pool_type","evoked"); dim=request.args.get("dimension","valence")
        if not Config.validate_pool_type(pool) or not Config.validate_dimension(dim):
            raise ValueError("Invalid pool or dimension")
        return {"pool_type":pool,"dimension":dim}
    def counts(payload):
        for k in ("annotator_total_annotations","annotator_completed_tasks"):
            if k in payload: session[k]=payload[k]
    @app.get("/")
    def index():
        return render_template("index.html",dimensions=Config.DIMENSION_LABELS,pool_types=Config.POOL_TYPE_LABELS)
    @app.get("/comparison")
    def comparison():
        current=state()
        if not current: return "Start an annotation session first.",403
        return render_template("comparison.html",annotator_id=current["annotator_id"],pool_type=current["pool_type"],
            dimension=current["dimension"],dimension_label=Config.DIMENSION_LABELS[current["dimension"]],
            pool_type_label=Config.POOL_TYPE_LABELS[current["pool_type"]])
    @app.post("/api/start_session")
    def start_session():
        payload=service.start_session(request.get_json(force=True))
        session.clear(); session.update(payload); session.permanent=True
        return jsonify(success=True,**{k:payload[k] for k in ("pool_type","dimension","annotator_id","total_videos","annotator_total_annotations") if k in payload})
    @app.get("/api/get_next_pair")
    def next_pair():
        if not state(): return jsonify(success=False,error="Start a session first"),403
        payload=service.get_next_pair(state()); counts(payload)
        return jsonify(success=True,**public_payload(payload))
    @app.post("/api/submit_comparison")
    def submit():
        if not state(): return jsonify(success=False,error="Start a session first"),403
        payload=service.submit_result(state(),request.get_json(force=True),trueskill_mgr); counts(payload)
        return jsonify(success=True,**public_payload(payload))
    @app.get("/api/get_stats")
    def public_stats():
        if not state(): return jsonify(success=False,error="Start a session first"),403
        stats=service.get_stats(state())
        return jsonify(success=True,stats={k:stats[k] for k in ("total_videos","total_comparisons","full_complete") if k in stats})
    @app.get("/admin")
    @admin_required
    def admin(): return render_template("admin.html")
    @app.get("/api/admin/report")
    @admin_required
    def report():
        selected=selected_pool()
        return jsonify(success=True,stats=service.get_stats(selected),ranking=service.get_mu_ranking(**selected),annotators=service.get_annotator_stats(**selected))
    @app.get("/api/get_mu_ranking")
    @admin_required
    def ranking(): return jsonify(success=True,ranking=service.get_mu_ranking(**selected_pool()))
    @app.get("/api/get_annotator_stats")
    @admin_required
    def raters(): return jsonify(success=True,annotator_stats=service.get_annotator_stats(**selected_pool()))
    @app.get("/api/get_progress_estimate")
    @admin_required
    def progress(): return jsonify(success=True,estimate=service.get_stats(selected_pool()))
    @app.get("/api/export_batch_json")
    @admin_required
    def export():
        path,_=service.export_batch_json(selected_pool())
        return send_file(path,as_attachment=True,download_name=path.name)
    @app.get("/videos/<emotion_track>/<path:filename>")
    def video(emotion_track,filename):
        if not Config.validate_emotion_track(emotion_track): return "Unknown track",404
        pool="evoked" if emotion_track=="elicitation" else "expressed"
        folder=Config.VIDEOS_DIR/(pool+"_videos")
        if not folder.is_dir(): folder=Config.VIDEOS_DIR/emotion_track
        return send_from_directory(folder,filename)
    @app.get("/api/video_info/<pool_type>/<video_filename>")
    def transcript(pool_type,video_filename):
        return jsonify(success=True,transcript=SubtitleService.get_transcript(pool_type,video_filename))
    @app.post("/api/logout")
    def logout():
        session.clear(); return jsonify(success=True,redirect="/")
    @app.errorhandler(ValueError)
    @app.errorhandler(FileNotFoundError)
    def invalid_request(exc): return jsonify(success=False,error=str(exc)),400
    # Each WSGI worker could otherwise create a duplicate daily optimization job.
    if Config.ENABLE_NIGHTLY_SCHEDULER and not testing:
        from apscheduler.schedulers.background import BackgroundScheduler
        from services.nightly_mle_service import run_mle_for_all_dimensions
        scheduler=BackgroundScheduler(timezone=Config.NIGHTLY_MLE_TZ)
        scheduler.add_job(lambda:run_mle_for_all_dimensions(Config.DATABASE_URL),"cron",hour=Config.NIGHTLY_MLE_HOUR,minute=0,
                          id="human_bpa",max_instances=1,coalesce=True)
        scheduler.start(); app.extensions["bpa_scheduler"]=scheduler
        import atexit
        atexit.register(lambda:scheduler.shutdown(wait=False))
    return app

if __name__=="__main__":
    Config.ensure_runtime_dirs()
    create_app().run(host=Config.APP_HOST,port=Config.APP_PORT,debug=Config.FLASK_DEBUG)
