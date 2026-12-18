import glob
import itertools
import os
import smtplib
import warnings
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ==========================================
# 設定パラメータ（PROTO-RAICE-Re0930 Ver 1.0）
# ==========================================
MODELS_DIR = "models_Re0930"
PRED_DIR = "predictions_Re0930"
MIN_DATE = "2026-10-11"
TIME_START = "09:00"
TIME_END = "11:00"

MAX_CHAMPIONS = 5
MAX_EVAL_RACES = 200
PAYOUT_CAP = 200000

SAFETY_TH = 0.40
CHAOS_TH = 0.30
CHAOS_CUT_RATE = 0.35
CHAOS_RANKS = [0, 8, 9, 10, 12, 14]
CHAOS_ENVS = {"Chaos_A", "Chaos_B", "Max-Chaos_A", "Max-Chaos_B"}

FEAT_COLS = [
    "P1", "P2", "P3", "P_Std", "P_Skew", "P_Kurt", "race_no", "place", "horse_count",
    "odds_gap_1_2", "odds_gap_3_4", "odds_gap_max", "Tail_Prob_Sum", "Count_Under_10", "P1_P2_Ratio",
    "Age_Mean", "Age_Std", "Mare_Ratio", "Weight_Mean", "Weight_Std", "Weight_Range",
    "Affil_Mix", "Top1_Bracket", "Top1_Weight", "Top3_Bracket_Mean",
]

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


# ==========================================
# 1. データ読み込み・フィルタリング
# ==========================================
def load_and_merge_data():
    odds_dfs = []
    for f in sorted(glob.glob("*_Re_odds.csv")):
        try:
            df_tmp = pd.read_csv(f, dtype={"game_id": str, "time": str})
        except Exception:
            continue
        if df_tmp.empty or "time" not in df_tmp.columns or "date" not in df_tmp.columns:
            continue
        df_tmp.columns = [c.strip() for c in df_tmp.columns]
        df_tmp["date"] = pd.to_datetime(df_tmp["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df_tmp["time"] = df_tmp["time"].astype(str).str.strip().str.zfill(5)
        df_tmp = df_tmp[
            (df_tmp["date"] >= MIN_DATE) &
            (df_tmp["time"] >= TIME_START) &
            (df_tmp["time"] <= TIME_END)
        ]
        if not df_tmp.empty:
            odds_dfs.append(df_tmp)

    if not odds_dfs:
        return pd.DataFrame(), pd.DataFrame()

    df_odds = pd.concat(odds_dfs, ignore_index=True)
    df_odds["game_id"] = df_odds["game_id"].astype(str).str.strip()
    df_odds["odds"] = pd.to_numeric(df_odds["odds"], errors="coerce")
    df_odds = df_odds.drop_duplicates(subset=["game_id", "horse_no"], keep="last")

    res_dfs = []
    if os.path.exists("past_results_0230.csv"):
        res_dfs.append(pd.read_csv("past_results_0230.csv", dtype={"game_id": str, "Winning_Numbers": str}))
    if os.path.exists("master_results.csv"):
        res_dfs.append(pd.read_csv("master_results.csv", dtype={"game_id": str, "Winning_Numbers": str}))

    df_res = pd.concat(res_dfs, ignore_index=True)
    df_res.columns = [c.strip() for c in df_res.columns]
    df_res["game_id"] = df_res["game_id"].astype(str).str.strip()
    df_res["date"] = pd.to_datetime(df_res["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df_res["Points"] = pd.to_numeric(df_res["Points"], errors="coerce")
    df_res = df_res.dropna(subset=["Points"]).drop_duplicates(subset=["game_id"], keep="last")

    return df_odds, df_res


def get_valid_horses(df_race):
    df_tmp = df_race.copy()
    df_tmp["odds"] = pd.to_numeric(df_tmp["odds"], errors="coerce")
    return df_tmp[df_tmp["odds"].notna() & (df_tmp["odds"] > 0)].sort_values("odds").reset_index(drop=True)


def extract_features(df_race):
    valid = get_valid_horses(df_race)
    horse_count = len(valid)
    if horse_count < 5:
        return None

    probs = [(1 / o) * 100 for o in valid["odds"]]
    odds_diff = valid["odds"].diff().dropna()
    gap_1_2 = valid["odds"].iloc[1] - valid["odds"].iloc[0]
    gap_3_4 = valid["odds"].iloc[3] - valid["odds"].iloc[2]
    gap_max = odds_diff.head(10).max() if horse_count >= 10 else odds_diff.max()

    ages = pd.to_numeric(valid["age"], errors="coerce").dropna() if "age" in valid.columns else pd.Series([3.0])
    weights = pd.to_numeric(valid["weight"], errors="coerce").dropna() if "weight" in valid.columns else pd.Series([55.0])
    brackets = pd.to_numeric(valid["bracket_no"], errors="coerce").fillna(4.5) if "bracket_no" in valid.columns else pd.Series([4.5] * horse_count)

    age_mean = float(ages.mean()) if not ages.empty else 3.0
    age_std = float(ages.std(ddof=0)) if len(ages) > 1 else 0.0
    mare_ratio = float((valid["sex"].astype(str).str.strip() == "牝").mean()) if "sex" in valid.columns else 0.0

    weight_mean = float(weights.mean()) if not weights.empty else 55.0
    weight_std = float(weights.std(ddof=0)) if len(weights) > 1 else 0.0
    weight_range = float(weights.max() - weights.min()) if not weights.empty else 0.0

    if "affiliation" in valid.columns:
        affil_counts = valid["affiliation"].astype(str).str.strip().value_counts(normalize=True)
        affil_mix = float(1.0 - affil_counts.iloc[0]) if not affil_counts.empty else 0.0
    else:
        affil_mix = 0.0

    top1_bracket = float(brackets.iloc[0])
    top1_weight = float(pd.to_numeric(valid["weight"].iloc[0], errors="coerce")) if "weight" in valid.columns else weight_mean
    if np.isnan(top1_weight):
        top1_weight = weight_mean
    top3_bracket_mean = float(brackets.iloc[:3].mean())

    return {
        "game_id": str(df_race["game_id"].iloc[0]).strip(),
        "date": str(df_race["date"].iloc[0]).strip(),
        "place": str(df_race["place"].iloc[0]).strip(),
        "race_no": int(df_race["race_no"].iloc[0]),
        "P1": probs[0],
        "P2": probs[1],
        "P3": probs[2],
        "P_Std": float(np.std(probs[:5])),
        "P_Skew": float(skew(probs)),
        "P_Kurt": float(kurtosis(probs)),
        "horse_count": horse_count,
        "odds_gap_1_2": float(gap_1_2),
        "odds_gap_3_4": float(gap_3_4),
        "odds_gap_max": float(gap_max),
        "Tail_Prob_Sum": float(sum(probs[-5:])) if horse_count >= 5 else 0.0,
        "Count_Under_10": int(len(valid[valid["odds"] < 10.0])),
        "P1_P2_Ratio": float(probs[0] / probs[1]) if probs[1] > 0 else 1.0,
        "Age_Mean": age_mean,
        "Age_Std": age_std,
        "Mare_Ratio": mare_ratio,
        "Weight_Mean": weight_mean,
        "Weight_Std": weight_std,
        "Weight_Range": weight_range,
        "Affil_Mix": affil_mix,
        "Top1_Bracket": top1_bracket,
        "Top1_Weight": top1_weight,
        "Top3_Bracket_Mean": top3_bracket_mean,
    }


def convert_points_to_8env(points):
    if points < 3000: return "Safety_A"
    elif points < 10000: return "Safety_B"
    elif points < 25000: return "Standard_A"
    elif points < 50000: return "Standard_B"
    elif points < 100000: return "Chaos_A"
    elif points < 200000: return "Chaos_B"
    elif points < 500000: return "Max-Chaos_A"
    else: return "Max-Chaos_B"


def create_pipeline():
    num_cols = [c for c in FEAT_COLS if c != "place"]
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["place"]),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42)),
    ])


def build_dataset(df_odds, df_res):
    res_map = df_res.set_index("game_id").to_dict("index")
    rows = []
    for g_id, df_r in df_odds.groupby("game_id"):
        if g_id not in res_map or pd.isna(res_map[g_id]["Points"]):
            continue
        f = extract_features(df_r)
        if f:
            f["Points"] = int(res_map[g_id]["Points"])
            f["Winning_Numbers"] = str(res_map[g_id]["Winning_Numbers"]).strip()
            f["target_env"] = convert_points_to_8env(f["Points"])
            rows.append(f)
    return pd.DataFrame(rows).sort_values(["date", "game_id"]).reset_index(drop=True)


def generate_box_combos(valid, ranks, cut_rate=0.0):
    safe_idx = [r for r in ranks if r < len(valid)]
    if len(safe_idx) < 3:
        return [], [], []
    horses = sorted([int(valid.iloc[r]["horse_no"]) for r in safe_idx])
    perms = list(itertools.permutations(safe_idx, 3))
    scored = []
    for p in perms:
        score = valid.iloc[p[0]]["odds"] * valid.iloc[p[1]]["odds"] * valid.iloc[p[2]]["odds"]
        h_str = f"{int(valid.iloc[p[0]]['horse_no'])}-{int(valid.iloc[p[1]]['horse_no'])}-{int(valid.iloc[p[2]]['horse_no'])}"
        scored.append((h_str, score))
    scored.sort(key=lambda x: x[1])
    cut_cnt = int(len(scored) * cut_rate)
    excluded = [x[0] for x in scored[:cut_cnt]]
    purchased = [x[0] for x in scored[cut_cnt:]]
    return horses, purchased, excluded


# ==========================================
# 2. 歴代チャンピオン vs チャレンジャー 評価・選抜
# ==========================================
def evaluate_model(mdl, df_eval, df_odds):
    X_eval = df_eval[FEAT_COLS]
    preds = mdl.predict(X_eval)
    probs = mdl.predict_proba(X_eval)
    classes = list(mdl.classes_)
    env_acc = accuracy_score(df_eval["target_env"], preds) * 100

    s_bet = s_ret = s_cnt = s_hit = 0
    c_bet = c_ret_cap = 0

    for idx, (_, row) in enumerate(df_eval.iterrows()):
        p_env = preds[idx]
        conf = probs[idx][classes.index(p_env)]
        g_id = row["game_id"]
        win_nums = row["Winning_Numbers"]
        payout = row["Points"]
        valid = get_valid_horses(df_odds[df_odds["game_id"] == g_id])

        if p_env == "Safety_A" and conf >= SAFETY_TH and len(valid) >= 3:
            horses = sorted([int(valid.iloc[i]["horse_no"]) for i in [0, 1, 2]])
            trio = "-".join(map(str, horses))
            s_cnt += 1
            s_bet += 600
            if win_nums == trio:
                s_hit += 1
                s_ret += payout
        elif p_env in CHAOS_ENVS and conf >= CHAOS_TH:
            _, purchased, _ = generate_box_combos(valid, CHAOS_RANKS, CHAOS_CUT_RATE)
            if not purchased:
                continue
            c_bet += len(purchased) * 100
            purchased_trios = {"-".join(sorted(c.split("-"), key=int)) for c in purchased}
            if win_nums in purchased_trios:
                c_ret_cap += min(payout, PAYOUT_CAP)

    s_roi = (s_ret / s_bet * 100) if s_bet > 0 else 0.0
    c_roi_cap = (c_ret_cap / c_bet * 100) if c_bet > 0 else 0.0
    total_score = (env_acc * 2.0) + (s_roi * 0.5) + (c_roi_cap * 0.3)

    return {
        "score": total_score,
        "env_acc": env_acc,
        "s_roi": s_roi,
        "c_roi_cap": c_roi_cap,
    }


def select_best_model(df_all, df_odds):
    eval_n = min(MAX_EVAL_RACES, max(30, int(len(df_all) * 0.2)))
    df_tr = df_all.iloc[:-eval_n]
    df_ev = df_all.iloc[-eval_n:]

    candidates = []

    for path in sorted(glob.glob(os.path.join(MODELS_DIR, "*.joblib"))):
        bundle = joblib.load(path)
        metrics = evaluate_model(bundle["model"], df_ev, df_odds)
        candidates.append({
            "name": os.path.basename(path),
            "path": path,
            "is_new": False,
            "model": bundle["model"],
            **metrics,
        })

    chal_eval_model = create_pipeline()
    chal_eval_model.fit(df_tr[FEAT_COLS], df_tr["target_env"])
    chal_metrics = evaluate_model(chal_eval_model, df_ev, df_odds)

    now_tag = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M")
    chal_name = f"champ_Re0930_{now_tag}.joblib"
    candidates.append({
        "name": f"{chal_name} (NEW)",
        "path": os.path.join(MODELS_DIR, chal_name),
        "is_new": True,
        "model": None,
        **chal_metrics,
    })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    top_candidates = candidates[:MAX_CHAMPIONS]
    for c in top_candidates:
        if c["is_new"]:
            full_model = create_pipeline()
            full_model.fit(df_all[FEAT_COLS], df_all["target_env"])
            c["model"] = full_model
            joblib.dump(
                {"model": full_model, "trained_races": len(df_all), "last_date": df_all["date"].max()},
                c["path"],
            )

    for c in candidates[MAX_CHAMPIONS:]:
        if not c["is_new"] and os.path.exists(c["path"]):
            os.remove(c["path"])

    best = top_candidates[0]
    return best, candidates, eval_n


# ==========================================
# 3. Gmail送信
# ==========================================
def send_gmail(subject, body):
    addr = os.environ.get("GMAIL_ADDRESS")
    pw = os.environ.get("GMAIL_APP_PASSWORD")
    if not addr or not pw:
        print("⚠️ GMAIL_ADDRESS / GMAIL_APP_PASSWORD が未設定のためメール送信をスキップしました。")
        return

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = addr
    msg["To"] = addr

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(addr, pw)
        server.send_message(msg)
    print("✅ Gmail送信完了")


# ==========================================
# 4. メイン実行
# ==========================================
def main():
    df_odds, df_res = load_and_merge_data()
    if df_odds.empty:
        print("⚠️ 対象の Re0930 オッズデータが見つかりません。")
        return

    today_jst = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    df_target = df_odds[df_odds["date"] == today_jst]
    if df_target.empty:
        print(f"ℹ️ 本日（{today_jst}）の Re0930 開催データがないため終了します。")
        return
    target_date = today_jst

    df_all = build_dataset(df_odds, df_res)
    if len(df_all) < 50:
        print(f"⚠️ 学習用データが不足しています（{len(df_all)}R）。")
        return

    best, ranking, eval_n = select_best_model(df_all, df_odds)
    model = best["model"]

    lines = []
    lines.append(f"🏇 PROTO-RAICE-Re0930 Ver 1.0 自動予想 ({target_date})")
    lines.append(f"学習データ総数: {len(df_all)}R (10/11以降・09:00-11:00)")
    lines.append("=" * 52)
    lines.append(f"🏆 モデル比較ランキング（直近{eval_n}R評価）")
    for i, r in enumerate(ranking, 1):
        mark = "👑" if i == 1 else f"{i}位"
        lines.append(
            f"  {mark} {r['name']} | Score:{r['score']:.1f} "
            f"(環境:{r['env_acc']:.1f}% / 堅ROI:{r['s_roi']:.1f}% / 穴Cap:{r['c_roi_cap']:.1f}%)"
        )
    lines.append("=" * 52)

    pred_rows = []
    total_safety = total_chaos = total_pass = 0
    total_safety_cost = total_chaos_cost = 0
    race_lines = []

    for (place, r_no, g_id), df_r in df_target.groupby(["place", "race_no", "game_id"]):
        feats = extract_features(df_r)
        if not feats:
            continue

        X_pred = pd.DataFrame([feats])[FEAT_COLS]
        probs = model.predict_proba(X_pred)[0]
        pred_env = model.predict(X_pred)[0]
        conf = float(probs[np.where(model.classes_ == pred_env)[0][0]])
        valid = get_valid_horses(df_r)

        if pred_env == "Safety_A" and conf >= SAFETY_TH:
            horses, purchased, excluded = generate_box_combos(valid, [0, 1, 2], 0.0)
            category = "Safety"
            status = "🔥 【勝負：堅実枠】"
            total_safety += 1
            total_safety_cost += len(purchased) * 100
        elif pred_env in CHAOS_ENVS and conf >= CHAOS_TH:
            horses, purchased, excluded = generate_box_combos(valid, CHAOS_RANKS, CHAOS_CUT_RATE)
            category = "Chaos"
            status = "⚡ 【勝負：大穴枠】"
            total_chaos += 1
            total_chaos_cost += len(purchased) * 100
        else:
            category = "Pass"
            if pred_env == "Safety_A":
                reason = f"確信度不足 {conf*100:.1f}% < 40%"
                horses, purchased, excluded = generate_box_combos(valid, [0, 1, 2], 0.0)
            elif pred_env in CHAOS_ENVS:
                reason = f"確信度不足 {conf*100:.1f}% < 30%"
                horses, purchased, excluded = generate_box_combos(valid, CHAOS_RANKS, CHAOS_CUT_RATE)
            else:
                reason = f"見送り環境 {pred_env}"
                horses, purchased, excluded = generate_box_combos(valid, [0, 1, 2, 3], 0.0)
            status = f"⏭️ 【見送り】({reason})"
            total_pass += 1

        bet_points = len(purchased)
        bet_cost = bet_points * 100
        box_str = ", ".join(map(str, horses))

        pred_rows.append({
            "date": target_date,
            "game_id": g_id,
            "place": place,
            "race_no": r_no,
            "pred_env": pred_env,
            "confidence": round(conf * 100, 1),
            "category": category,
            "box_horses": "-".join(map(str, horses)),
            "purchased_combos": ";".join(purchased),
            "bet_points": bet_points,
            "bet_cost": bet_cost,
        })

        race_lines.append(f"\n[{place} {r_no:02d}R] {status}")
        race_lines.append(f"  環境: {pred_env} | 確信度: {conf*100:.1f}% | 頭数: {len(valid)}頭")
        if category in ("Safety", "Chaos"):
            race_lines.append(f"  買い目BOX: [{box_str}] ➔ {bet_points}点 ({bet_cost:,}円)")
            if excluded:
                race_lines.append(f"  ✂️ JRA除外リスト ({len(excluded)}点):")
                for i in range(0, len(excluded), 6):
                    race_lines.append("     " + " / ".join(excluded[i:i+6]))
        else:
            race_lines.append(f"  参考BOX  : [{box_str}] ({bet_points}点 / 購入なし)")

    pred_csv_path = os.path.join(PRED_DIR, f"pred_{target_date}.csv")
    pd.DataFrame(pred_rows).to_csv(pred_csv_path, index=False, encoding="utf-8-sig")
    print(f"💾 予測CSV保存完了: {pred_csv_path}")

    lines.append(f"📊 {target_date} サマリー")
    lines.append(f"  🔥 堅実枠: {total_safety}R / {total_safety_cost:,}円")
    lines.append(f"  ⚡ 大穴枠: {total_chaos}R / {total_chaos_cost:,}円")
    lines.append(f"  ⏭️ 見送り: {total_pass}R")
    lines.append("=" * 52)
    lines.extend(race_lines)

    body = "\n".join(lines)
    subject = f"🏇 PROTO-RAICE-Re0930予想 ({target_date}) 堅実{total_safety}R / 大穴{total_chaos}R"
    send_gmail(subject, body)


if __name__ == "__main__":
    main()
