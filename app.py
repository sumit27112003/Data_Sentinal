"""Data Sentinel: Streamlit interface. All machine-learning logic lives in ml_pipeline.py.
Run:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.metrics import auc, confusion_matrix, roc_curve

import ml_pipeline as ml

pio.templates["glass"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.04)", font=dict(color="#e8ebf5"),
    xaxis=dict(gridcolor="rgba(255,255,255,.12)"), yaxis=dict(gridcolor="rgba(255,255,255,.12)")))
PAL = ["#6366f1", "#ec4899", "#10b981", "#f59e0b", "#06b6d4", "#8b5cf6", "#ef4444", "#84cc16"]
px.defaults.color_discrete_sequence = PAL
GRAD = ["#2563eb,#06b6d4", "#7c3aed,#ec4899", "#059669,#84cc16", "#ea580c,#f59e0b", "#db2777,#8b5cf6", "#0891b2,#6366f1"]
ICON = ["📂", "🎯", "🧹", "🧬", "🤖", "📊"]
SUB = ["Bring your dataset and take a first look", "Choose what to predict", "Fix missing values, outliers and duplicates",
       "Keep the features that carry signal", "Compare models with cross-validation", "Evaluate on unseen data and predict"]

st.set_page_config(page_title="Data Sentinel", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.stApp{background-image:radial-gradient(circle at 8% 0%,rgba(91,140,255,.16),transparent 38%),radial-gradient(circle at 95% 8%,rgba(168,85,247,.16),transparent 34%),radial-gradient(circle at 50% 100%,rgba(14,165,233,.10),transparent 40%)}
.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#1e3a8a,#5b21b6 55%,#0ea5e9);color:#fff;padding:30px 34px;border-radius:20px;margin-bottom:16px;box-shadow:0 14px 40px rgba(91,33,182,.35)}
.hero:before,.hero:after{content:"";position:absolute;border-radius:50%;filter:blur(60px);opacity:.5}
.hero:before{width:260px;height:260px;background:#f472b6;right:-60px;top:-90px}.hero:after{width:220px;height:220px;background:#22d3ee;left:30%;bottom:-120px}
.hero h1{margin:0;color:#fff;position:relative}.hero p{margin:6px 0 0;opacity:.92;position:relative}
.chips span{display:inline-block;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.32);border-radius:20px;padding:3px 12px;margin:12px 6px 0 0;font-size:13px;position:relative}
.banner{display:flex;align-items:center;gap:14px;color:#fff;border-radius:16px;padding:14px 20px;margin-bottom:14px;box-shadow:0 8px 22px rgba(0,0,0,.18)}
.banner .ic{font-size:32px}.banner h3{margin:0;color:#fff;font-size:20px}.banner p{margin:0;opacity:.93;font-size:14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:8px 0 16px}
.kpi{color:#fff;border-radius:16px;padding:14px 16px;box-shadow:0 8px 20px rgba(0,0,0,.18)}.kpi small{opacity:.92;display:block}.kpi b{font-size:26px}
[data-testid="stExpander"]{border:1px solid rgba(139,92,246,.45);border-left:6px solid #8b5cf6;border-radius:14px;background:rgba(139,92,246,.07)}
[data-testid="stBaseButton-primary"]{background:linear-gradient(120deg,#4f46e5,#9333ea);border:0;color:#fff;box-shadow:0 4px 14px rgba(124,58,237,.4)}
[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12)}[data-testid="stBaseButton-secondary"]{border-radius:10px}
div[data-testid="stColumn"]:has(#rail-marker){position:sticky;top:3.5rem;align-self:flex-start;background:rgba(124,58,237,.08);border:1px solid rgba(124,58,237,.32);border-radius:18px;padding:14px}
h2,h3{background:linear-gradient(90deg,#6366f1,#ec4899);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.banner h3,.hero h1{-webkit-text-fill-color:#fff;background:none}
.hl{display:flex;align-items:center;gap:18px;position:relative}.logo{width:68px;height:68px;flex:none;filter:drop-shadow(0 6px 14px rgba(0,0,0,.35));animation:flt 4s ease-in-out infinite}
@keyframes flt{50%{transform:translateY(-5px)}}
.welcome{border-radius:18px;padding:10px 14px;margin:6px 0 14px;background:rgba(124,58,237,.07);border:1px solid rgba(124,58,237,.28)}
.flow{width:100%;height:auto}.fl{stroke:#a78bfa;stroke-width:3;stroke-dasharray:8 10;animation:dash 1.2s linear infinite}@keyframes dash{to{stroke-dashoffset:-36}}
.nd circle{transform-box:fill-box;transform-origin:center;animation:pulse 2.6s ease-in-out infinite}@keyframes pulse{50%{transform:scale(1.1)}}
.nd text{text-anchor:middle}.nd .em{font-size:28px}.nd .lb{font-size:14px;font-weight:600;fill:#7c3aed}@media (prefers-color-scheme: dark){.nd .lb{fill:#c4b5fd}}
</style><div class="hero"><div class="hl"><svg class="logo" viewBox="0 0 64 64"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#c4b5fd"/></linearGradient></defs><path d="M32 4 8 13v16c0 15 10 27 24 31 14-4 24-16 24-31V13z" fill="url(#lg)"/><path d="M20 33l8 8 17-18" stroke="#5b21b6" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round"/><circle cx="50" cy="12" r="4.5" fill="#22d3ee"/></svg><div><h1>Data Sentinel</h1><p>Upload data → clean → select features → train → compare → predict. Each step teaches the key machine-learning idea behind it.</p></div></div>
<div class="chips"><span>🧹 Leak-free cleaning</span><span>🧬 Feature ranking</span><span>🤖 5 models</span><span>📊 Interactive charts</span><span>🎓 Learn as you go</span></div></div>""", unsafe_allow_html=True)

S = st.session_state
S.setdefault("cfg", {}); S.setdefault("step", 0); S.setdefault("reached", 0)
STEPS = ["Upload data", "Set goal", "Clean data", "Select features", "Train models", "Results"]
ALL = ["Linear / Logistic", "KNN", "Decision Tree", "Random Forest", "Gradient Boosting"]
D = dict(target=None, test=20, num_imp="median", cat_imp="most_frequent", outliers="clip", drop_pct=50, dedupe=True, drop_rows=False,
         k=None, red=False, chosen=ALL[:4], knn=5, depth=6, trees=150, folds=5, final="Auto (best cross-validation score)")


# ---------------------------------------------------------------- state helpers
def cv(key):
    """Current value of a setting: live widget value, else the remembered one, else the default."""
    return S.get("w_" + key, S.cfg.get(key, D.get(key)))


def widget(fn, key, *a, init=None, **kw):
    """Create a widget whose value survives while its step is not on screen."""
    wk = "w_" + key
    if wk not in S:
        S[wk] = S.cfg.get(key, init if init is not None else D.get(key))
    if fn is st.selectbox or fn is st.radio:
        if S[wk] not in a[1]: S[wk] = a[1][0]
    if fn in (st.slider, st.number_input) and len(a) > 2 and isinstance(S[wk], (int, float)):
        S[wk] = min(max(S[wk], a[1]), a[2])
    if fn is st.multiselect:
        S[wk] = [x for x in S[wk] if x in a[1]]
    val = fn(*a, key=wk, **kw)
    S.cfg[key] = val
    return val


GLASS_CSS = """
.stApp{background:linear-gradient(135deg,#070b1f 0%,#1a1046 50%,#06283d 100%)!important;color:#e8ebf5}
[data-testid="stHeader"]{background:transparent}
.stApp p,.stApp li,.stApp label,.stApp span,.stApp small,[data-testid="stWidgetLabel"] *,[data-testid="stCaptionContainer"] *,[data-testid="stMarkdownContainer"],[data-testid="stExpander"] summary *{color:#e8ebf5!important}
.banner *,.kpi *,.hero *{color:#fff!important}
[data-testid="stExpander"],div[data-testid="stColumn"]:has(#rail-marker),[data-testid="stFileUploader"] section,[data-testid="stPlotlyChart"],.welcome{background:rgba(255,255,255,.07)!important;backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,.18)!important;border-radius:16px}
[data-testid="stExpander"] details,[data-testid="stExpander"] summary,[data-testid="stExpanderDetails"]{background:transparent!important}
[data-testid="stExpander"] summary:hover{background:rgba(255,255,255,.09)!important}
[data-testid="stExpander"] summary *{color:#f1f3ff!important}
[data-testid="stPlotlyChart"] .main-svg{background:transparent!important}
[data-testid="stAlert"]{background:rgba(255,255,255,.09)!important;border:1px solid rgba(255,255,255,.2);border-radius:12px}
[data-testid="stAlert"] *{color:#f1f3ff!important}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]){border-left:5px solid #34d399}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]){border-left:5px solid #60a5fa}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]){border-left:5px solid #fbbf24}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]){border-left:5px solid #f87171}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],input,textarea{background:rgba(255,255,255,.09)!important;border-color:rgba(255,255,255,.22)!important}
[data-baseweb="select"] *,input,textarea{color:#fff!important}
[data-baseweb="select"] svg{fill:#fff!important}
input::placeholder{color:rgba(255,255,255,.55)!important}
[data-testid="stNumberInputStepUp"],[data-testid="stNumberInputStepDown"]{background:rgba(255,255,255,.1)!important;color:#fff!important}
[data-baseweb="popover"] [data-baseweb="menu"],[data-baseweb="popover"] ul{background:#1d1650!important}
[data-baseweb="popover"] li,[data-baseweb="popover"] li *,[role="option"],[role="option"] *{color:#fff!important}
[data-baseweb="popover"] li:hover,[role="option"]:hover{background:rgba(139,92,246,.45)!important}
[data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.08)!important;border:1px solid rgba(255,255,255,.25)!important}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondary"] *{color:#fff!important}
[data-testid="stCode"],[data-testid="stCode"] pre,[data-testid="stCode"] code{background:rgba(0,0,0,.4)!important}
[data-testid="stCode"] *{color:#d2dbff!important}
@media (prefers-color-scheme: light){[data-testid="stDataFrame"]{filter:invert(.92) hue-rotate(180deg);border-radius:12px}}
.nd .lb{fill:#c4b5fd}
"""
NODES = [("📂", "Upload"), ("🧹", "Clean"), ("🧬", "Select"), ("🤖", "Train"), ("🔮", "Predict")]
WELCOME = ('<div class="welcome"><svg class="flow" viewBox="0 0 760 150"><line class="fl" x1="70" y1="62" x2="690" y2="62"/>'
           + "".join(f'<g class="nd"><circle cx="{70 + i * 155}" cy="62" r="38" fill="url(#g{i})" style="animation-delay:{i * .4}s"/>'
                     f'<defs><linearGradient id="g{i}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{GRAD[i % 6].split(",")[0]}"/><stop offset="1" stop-color="{GRAD[i % 6].split(",")[1]}"/></linearGradient></defs>'
                     f'<text class="em" x="{70 + i * 155}" y="73">{e}</text><text class="lb" x="{70 + i * 155}" y="125">{n}</text></g>' for i, (e, n) in enumerate(NODES))
           + "</svg></div>")


def banner(i):
    st.markdown(f'<div class="banner" style="background:linear-gradient(120deg,{GRAD[i]})"><span class="ic">{ICON[i]}</span><div><h3>Step {i + 1} · {STEPS[i]}</h3><p>{SUB[i]}</p></div></div>', unsafe_allow_html=True)


def kpis(items):
    st.markdown('<div class="kpis">' + "".join(f'<div class="kpi" style="background:linear-gradient(135deg,{GRAD[j % 6]})"><small>{k}</small><b>{v}</b></div>' for j, (k, v) in enumerate(items)) + "</div>", unsafe_allow_html=True)


def show(fig, **kw):
    if S.get("glass"):   # explicit colours so no chart can fall back to a white background
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.04)", font_color="#e8ebf5")
        st.plotly_chart(fig, theme=None, **kw)
    else:
        st.plotly_chart(fig, **kw)


def goto(i):
    S.step = i
    S.reached = max(S.reached, i)


@st.cache_data(show_spinner=False)
def prep(df, target, task, o, test_size):
    return ml.prepare(df, target, task, o, test_size)


def nav(i):
    a, b = st.columns(2)
    if i > 0: a.button("← Back", key=f"back{i}", on_click=goto, args=(i - 1,))
    if i < 4: b.button(f"Next: {STEPS[i + 1]} →", key=f"next{i}", type="primary", on_click=goto, args=(i + 1,), disabled=S.get("df") is None)


def learn(title, concept, code, points, quiz):
    """Short lesson: the idea, only the essential lines of ML code, and a quick check."""
    with st.expander(f"🎓 Learn: {title}", expanded=True):
        st.write(concept)
        st.code(code, "python")
        for p in points: st.markdown(f"- {p}")
        q, opts, ans, why = quiz
        pick = st.radio("🧠 " + q, opts, index=None, key="quiz_" + title)
        if pick is not None:
            ok = opts.index(pick) == ans
            if ok:
                st.success("Correct. " + why)
            else:
                st.error("Not quite. " + why)


LESSONS = lambda: [
    ("Step 1 · Explore the data", "Exploratory data analysis (EDA) means looking before changing anything. Size, types, missing values and duplicates decide every later choice.",
     "df.isna().sum()        # missing values per column\ndf.duplicated().sum()  # repeated rows\ndf.describe()          # spread of each numeric column",
     ["Many missing values in a column may mean dropping it rather than filling it.", "Check how balanced the target is; a rare class changes how you judge accuracy."],
     ("Why inspect the data before cleaning it?", ["To make the file smaller", "To choose cleaning steps that fit the problems actually present", "Models require it"], 1, "Choices such as fill vs drop depend on what you find.")),
    ("Step 2 · Frame the problem", "A category target means classification; a number means regression. Test rows are set aside so the final score is honest.",
     f"X_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size={cv('test') / 100}, random_state=42)   # stratify=y for classification",
     ["random_state makes the split repeatable.", "Stratifying keeps class proportions equal in train and test."],
     ("Why hold out test rows?", ["To speed up training", "To measure performance on data the model has never seen", "To remove outliers"], 1, "Scoring on training rows rewards memorisation.")),
    ("Step 3 · Clean and prepare", "Imputers, scalers and encoders are fitted on training rows only, then applied to test rows. Fitting on all rows leaks test information into training.",
     f"pre = ColumnTransformer([\n    ('num', Pipeline([('fill', SimpleImputer(strategy='{cv('num_imp') if cv('num_imp') != 'zero' else 'constant'}')), ('scale', StandardScaler())]), num_cols),\n    ('cat', Pipeline([('fill', SimpleImputer(...)), ('onehot', OneHotEncoder())]), cat_cols)])\nX_train_p = pre.fit_transform(X_train)   # LEARN the statistics here\nX_test_p = pre.transform(X_test)         # only APPLY them here",
     ["Standardising puts features on one scale, which KNN and linear models need.", "One-hot encoding turns each category into its own 0/1 column."],
     ("Why fit the imputer and scaler on training rows only?", ["It is faster", "To avoid leaking information from the test set", "Scalers need small data"], 1, "Test-set statistics would leak into training and inflate scores.")),
    ("Step 4 · Choose the signal", "Feature selection scores each feature against the target and keeps the strongest. Less noise means faster, steadier models.",
     "scores, _ = f_classif(X_train_p, y_train)        # f_regression for numeric targets\nkeep = np.argsort(-scores)[:k]                   # indices of the top-k features\nX_train_s = X_train_p[:, keep]",
     ["A high score means the feature separates the classes (or tracks the target) well.", "Scores look at one feature at a time, so they can miss interactions."],
     ("What does keeping fewer features mainly help with?", ["Less noise and faster models", "It always raises accuracy", "Removing the target"], 0, "Irrelevant features add noise, but fewer features do not guarantee higher accuracy.")),
    ("Step 5 · Train models", "Cross-validation splits the training rows into folds, trains on some and validates on the rest, giving an honest estimate of each model before the test rows are touched.",
     f"scores = cross_val_score(model, X_train_s, y_train, cv={cv('folds')})\nprint(scores.mean())           # expected performance\nmodel.fit(X_train_s, y_train)  # final fit on all training rows",
     ["Different algorithms make different assumptions about the data.", "Hyperparameters such as tree depth control how closely a model can fit."],
     ("A model scores 100% on training rows but poorly on test rows. This is called:", ["Underfitting", "Overfitting", "Good calibration"], 1, "It memorised the training data instead of learning general patterns.")),
    ("Step 6 · Evaluate and predict", "Evaluate once on unseen rows and compare with a naive baseline. A score only means something relative to simple guessing.",
     "pred = model.predict(X_test_s)\naccuracy_score(y_test, pred)                 # classification\nr2_score(y_test, pred)                       # regression\nDummyClassifier(strategy='most_frequent').fit(X_train_s, y_train).score(X_test_s, y_test)  # baseline",
     ["Compare cross-validation and test scores; a large gap suggests overfitting.", "Permutation importance shows which features the model really relies on."],
     ("Why compare a model with a baseline?", ["To show it beats a naive guess", "To lower the error", "scikit-learn requires it"], 0, "80% accuracy means little if always guessing the common class gives 79%.")),
]

# ---------------------------------------------------------------- layout: content left, vertical step bar right
df = S.get("df")
if df is None: S.step = 0
if S.step == 5 and "res" not in S: S.step = 4
main, rail = st.columns([3.6, 1], gap="large")

with rail:
    st.markdown('<span id="rail-marker"></span>', unsafe_allow_html=True)
    st.markdown("##### Pipeline")
    for i, name in enumerate(STEPS):
        locked = (df is None and i > 0) or (i == 5 and "res" not in S)
        st.button(f"{'✅' if i < S.reached and i != S.step else ICON[i]}  {name}", key=f"rail{i}", type="primary" if i == S.step else "secondary",
                  disabled=locked, width="stretch", on_click=goto, args=(i,))
    st.progress(min(S.reached, 5) / 5)
    st.caption(f"Step {S.step + 1} of {len(STEPS)}")
    st.toggle("🌙 Glass theme", key="glass")

# ---------------------------------------------------------------- upstream pipeline (cached; reads current settings)
if S.get("glass"):
    st.markdown(f"<style>{GLASS_CSS}</style>", unsafe_allow_html=True)
px.defaults.template = pio.templates.default = "glass" if S.get("glass") else "plotly"

C, err = None, None
if df is not None:
    try:
        target = cv("target") if cv("target") in df.columns else df.columns[-1]
        task = S.get("w_task:" + target, S.cfg.get("task:" + target, ml.guess_task(df[target])))
        cls = task == "Classification"
        o = dict(num_imp=cv("num_imp"), cat_imp=cv("cat_imp"), outliers=cv("outliers"), drop_pct=cv("drop_pct"), dedupe=cv("dedupe"), drop_rows=cv("drop_rows"))
        P = prep(df, target, task, o, cv("test") / 100)
        names, scores = P["names"], ml.feature_scores(P["Xtr_p"], P["ytr"], cls)
        k = min(cv("k") or ml.default_k(scores, len(names)), len(names))
        sel = ml.select_features(scores, P["Xtr_p"], k, cv("red"))
        C = dict(P=P, names=names, scores=scores, sel=sel, cls=cls, task=task, target=target, k=k, Xa=P["Xtr_p"][:, sel], Xb=P["Xte_p"][:, sel],
                 sig=repr([repr(cv(x)) for x in sorted(D)] + [target, task]))
    except Exception as ex:
        err = str(ex)


def need_ctx():
    if C is None:
        st.error(err or "Load data first."); return False
    return True


# ---------------------------------------------------------------- steps
def step_upload():
    up = st.file_uploader("Upload a CSV or Excel file", type=["csv", "tsv", "xlsx"])
    if up is not None and S.get("fname") != up.name:
        raw = pd.read_excel(up) if up.name.endswith("xlsx") else pd.read_csv(up, sep=None, engine="python")
        S.df, S.fname = ml.coerce(raw), up.name; S.pop("res", None); st.rerun()
    if st.button("…or use the sample customer-churn dataset"):
        S.df, S.fname = ml.coerce(ml.sample_df()), "sample"; S.pop("res", None); st.rerun()
    if df is None:
        st.markdown(WELCOME, unsafe_allow_html=True)
        kpis([("Guided steps", "6"), ("Models to compare", "5"), ("Lessons + quizzes", "6"), ("Your data", "stays local")])
        st.info("Upload a dataset (or load the sample) to begin.")
    else:
        kpis([("Rows", len(df)), ("Columns", df.shape[1]), ("Missing cells", int(df.isna().sum().sum())), ("Duplicate rows", int(df.duplicated().sum()))])
        st.dataframe(pd.DataFrame({"type": df.dtypes.astype(str), "missing %": (df.isna().mean() * 100).round(1), "unique": df.nunique()}), width="stretch")
        st.dataframe(df.head(50), width="stretch")
        st.subheader("Explore")
        e1, e2, e3 = st.columns(3)
        col = e1.selectbox("Column", df.columns)
        kind = e2.selectbox("Chart", ["Histogram / counts", "Box plot", "Donut", "Scatter", "Correlation heatmap"])
        numc = [x for x in df.columns if pd.api.types.is_numeric_dtype(df[x])]
        other = e3.selectbox("Compare with (scatter)", numc) if numc else None
        if kind == "Histogram / counts": fig = px.histogram(df, x=col)
        elif kind == "Box plot": fig = px.box(df, y=col) if col in numc else (px.box(df, x=col, y=numc[0]) if numc else None)
        elif kind == "Donut": fig = px.pie(df[col].value_counts().head(12).reset_index(), names=col, values="count", hole=.5)
        elif kind == "Scatter": fig = px.scatter(df, x=col, y=other, color=cv("target")) if col in numc and other else None
        else: fig = px.imshow(df[numc].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1) if len(numc) > 1 else None
        if fig:
            show(fig, width="stretch")
        else:
            st.caption("This chart needs numeric columns.")
        miss = (df.isna().mean() * 100)[lambda s: s > 0]
        if len(miss): show(px.bar(miss, labels={"value": "% missing", "index": "column"}, title="Missing values"), width="stretch")
    learn(*LESSONS()[0])


def step_goal():
    t = widget(st.selectbox, "target", "Target column (what should it predict?)", list(df.columns), init=df.columns[-1])
    g = ml.guess_task(df[t])
    task = widget(st.radio, "task:" + t, f"Task (auto-detected: {g})", ["Classification", "Regression"], init=g, horizontal=True)
    widget(st.slider, "test", "Hold out % of rows for testing", 10, 40)
    if task == "Classification": show(px.pie(df[t].astype(str).value_counts().reset_index(), names=t, values="count", hole=.5, title="Target distribution"), width="stretch")
    else: show(px.histogram(df, x=t, title="Target distribution"), width="stretch")
    learn(*LESSONS()[1])


def step_clean():
    c1, c2, c3 = st.columns(3)
    with c1: widget(st.selectbox, "num_imp", "Missing numbers", ["median", "mean", "zero"])
    with c2: widget(st.selectbox, "cat_imp", "Missing categories", ["most_frequent", "Unknown"])
    with c3: widget(st.selectbox, "outliers", "Outliers (IQR rule)", ["clip", "none", "remove"])
    widget(st.slider, "drop_pct", "Drop columns with more than X% missing", 10, 100)
    d1, d2 = st.columns(2)
    with d1: widget(st.checkbox, "dedupe", "Remove duplicate rows")
    with d2: widget(st.checkbox, "drop_rows", "Drop every row that has a missing value")
    if need_ctx():
        P = C["P"]
        st.success(f"Ready: {len(P['ytr'])} training rows, {len(P['yte'])} test rows, {len(C['names'])} encoded features.")
        with st.expander("Sentinel log", expanded=True):
            for line in P["log"]: st.write("•", line)
    learn(*LESSONS()[2])


def step_features():
    if need_ctx():
        names, sc, sel = C["names"], C["scores"], C["sel"]
        widget(st.slider, "k", "Keep top-K features", 1, len(names), init=C["k"])
        widget(st.checkbox, "red", "Drop redundant features (|correlation| > 0.95)")
        sf = pd.DataFrame({"feature": names, "score": sc, "kept": ["kept" if i in sel else "dropped" for i in range(len(names))]}).sort_values("score", ascending=False).head(40)
        show(px.bar(sf, x="score", y="feature", color="kept", orientation="h", title=f"Relevance to “{C['target']}”",
                               color_discrete_map={"kept": "#8b5cf6", "dropped": "#cbd5e1"}).update_layout(yaxis=dict(autorange="reversed"), height=max(300, 22 * len(sf))), width="stretch")
        if len(sel) > 1:
            show(px.imshow(pd.DataFrame(C["P"]["Xtr_p"][:, sel[:15]], columns=[names[i] for i in sel[:15]]).corr(), text_auto=".1f",
                                      color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation of kept features"), width="stretch")
    learn(*LESSONS()[3])


def step_models():
    if need_ctx():
        chosen = widget(st.multiselect, "chosen", "Models to compare", ALL)
        h1, h2, h3, h4 = st.columns(4)
        with h1: widget(st.number_input, "knn", "KNN neighbours", 1, 50)
        with h2: widget(st.number_input, "depth", "Tree max depth", 1, 30)
        with h3: widget(st.number_input, "trees", "Forest trees", 20, 500, step=10)
        with h4: widget(st.slider, "folds", "Cross-validation folds", 3, 10)
        final = widget(st.selectbox, "final", "Final model", [D["final"]] + chosen)
        if st.button("🚀 Train and compare", type="primary", disabled=not chosen):
            bar, P = st.progress(0.0), C["P"]
            try:
                tbl, models, best = ml.train_and_compare(C["Xa"], P["ytr"], C["Xb"], P["yte"], C["cls"], chosen, dict(k=cv("knn"), depth=cv("depth"), trees=cv("trees")), cv("folds"), final, bar.progress)
            except Exception as ex:
                st.error(f"Training failed: {ex}"); return
            S.res = dict(table=tbl, models=models, best=best, sig=C["sig"]); goto(5); st.rerun()
    learn(*LESSONS()[4])


def step_results():
    if not need_ctx(): return
    R, P, cls, Xa, Xb, sel, names, target = S.res, C["P"], C["cls"], C["Xa"], C["Xb"], C["sel"], C["names"], C["target"]
    if R["sig"] != C["sig"]: st.warning("Settings changed since the last run. Retrain in step 5 to refresh these results.")
    tbl, best = R["table"], R["best"]; model = R["models"][best]; yte = P["yte"]; pred = model.predict(Xb)
    m, base = ml.metrics(model, Xb, yte, cls), ml.baseline(Xa, P["ytr"], Xb, yte, cls)
    st.subheader(f"Selected model: {best}")
    if cls: kpis([("Accuracy", f"{m['main']:.1%}"), ("Macro F1", f"{m['f1']:.1%}"), ("Majority baseline", f"{base:.1%}")])
    else: kpis([("R²", f"{m['main']:.3f}"), ("RMSE", f"{m['rmse']:.3f}"), ("MAE", f"{m['mae']:.3f}"), ("Baseline RMSE", f"{base:.3f}")])
    st.subheader("Model comparison")
    tcol = "Test accuracy" if cls else "Test R²"
    st.dataframe(tbl.style.format({x: "{:.3f}" for x in tbl.columns if x != "Model"}).highlight_max(subset=["CV mean", tcol], color="#1c4a3a"), width="stretch")
    show(px.bar(tbl.melt(id_vars="Model", value_vars=["CV mean", tcol]), x="Model", y="value", color="variable", barmode="group",
                           title="Cross-validation vs test score (a big gap suggests overfitting)"), width="stretch")
    g1, g2 = st.columns(2)
    if cls:
        g1.plotly_chart(px.imshow(confusion_matrix(yte, pred), x=P["classes"], y=P["classes"], text_auto=True, color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"), title="Confusion matrix"), width="stretch")
        if len(P["classes"]) == 2 and hasattr(model, "predict_proba"):
            fpr, tpr, _ = roc_curve(yte, model.predict_proba(Xb)[:, 1])
            g2.plotly_chart(go.Figure([go.Scatter(x=fpr, y=tpr, name=f"AUC {auc(fpr, tpr):.3f}"), go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="chance")])
                            .update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate"), width="stretch")
    else:
        g1.plotly_chart(px.scatter(x=yte, y=pred, labels=dict(x="Actual", y="Predicted"), title="Actual vs predicted"), width="stretch")
        g2.plotly_chart(px.histogram(x=yte - pred, title="Residuals"), width="stretch")
    with st.spinner("Computing permutation importance…"):
        imp = ml.importance(model, Xb, yte, [names[i] for i in sel], cls)
    show(px.bar(imp, x="importance", y="feature", orientation="h", title="Permutation importance (score drop when a feature is shuffled)"), width="stretch")

    st.subheader("Try a prediction")
    row, cc = {x: np.nan for x in P["num"] + P["cat"]}, st.columns(3)
    for i, x in enumerate(ml.source_cols(names, sel, P["num"], P["cat"])):
        if x in P["num"]:
            v = cc[i % 3].text_input(x, placeholder="blank = imputed", key="p_" + x)
            try: row[x] = float(v)
            except ValueError: pass
        else:
            v = cc[i % 3].selectbox(x, ["(blank)"] + sorted(df[x].dropna().astype(str).unique()), key="p_" + x)
            row[x] = np.nan if v == "(blank)" else v
    if st.button("Predict"):
        out, proba = ml.predict_one(P, sel, model, row, cls)
        st.success(f"Predicted {target}: **{out if cls else round(out, 3)}**")
        if proba is not None: show(px.bar(x=P["classes"], y=proba, labels=dict(x="class", y="probability")), width="stretch")
    st.subheader("Downloads")
    clean = pd.DataFrame(np.vstack([Xa, Xb]), columns=[names[i] for i in sel]); clean[target] = np.concatenate([P["ytr"], yte])
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Trained model (.joblib)", ml.export_model(P, sel, model, target), "model.joblib")
    d2.download_button("⬇ Cleaned data (.csv)", clean.to_csv(index=False), "cleaned.csv", "text/csv")
    d3.download_button("⬇ Comparison (.csv)", tbl.to_csv(index=False), "comparison.csv", "text/csv")
    learn(*LESSONS()[5])


with main:
    banner(S.step)
    [step_upload, step_goal, step_clean, step_features, step_models, step_results][S.step]()
    nav(S.step)
