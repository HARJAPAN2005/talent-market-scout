import io
import secrets
from uuid import uuid4
from flask import (
    Flask,
    abort,
    render_template,
    request,
    send_file,
    session,
    redirect,
    url_for,
)
from langgraph.types import Command
from .analysis import Brief, markdown
from .graph import build, initial


def create_app(flow=None):
    app = Flask(__name__)
    app.secret_key = secrets.token_bytes(32)
    flow = flow or build()

    def config():
        return {"configurable": {"thread_id": session["thread"]}}

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "POST":
            if request.form.get("action") == "resume" and "thread" in session:
                snapshot = flow.get_state(config())
                if not snapshot.next:
                    return redirect(url_for("home"))
                flow.invoke(
                    Command(
                        resume={
                            k: request.form.get(k, "")
                            for k in snapshot.values["questions"]
                        }
                    ),
                    config(),
                )
            else:
                session["thread"] = str(uuid4())
                flow.invoke(
                    initial(
                        *(
                            request.form.get(k, "")
                            for k in [
                                "role",
                                "location",
                                "seniority",
                                "workplace",
                                "currency",
                            ]
                        )
                    ),
                    config(),
                )
            return redirect(url_for("home"))
        s = flow.get_state(config()).values if "thread" in session else {}
        return render_template("home.html", s=s, b=s.get("brief"))

    @app.post("/reset")
    def reset():
        session.clear()
        return redirect(url_for("home"))

    @app.get("/download/<kind>")
    def download(kind):
        if "thread" not in session or kind not in {"md", "json"}:
            abort(404)
        data = flow.get_state(config()).values.get("brief")
        if not data:
            abort(404)
        b = Brief.model_validate(data)
        content = markdown(b) if kind == "md" else b.model_dump_json(indent=2)
        return send_file(
            io.BytesIO(content.encode()),
            as_attachment=True,
            download_name=f"market-brief.{kind}",
            mimetype="text/plain" if kind == "md" else "application/json",
        )

    return app


if __name__ == "__main__":
    create_app().run(port=5055)
