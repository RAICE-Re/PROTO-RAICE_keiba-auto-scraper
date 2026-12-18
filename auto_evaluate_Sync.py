import os
import smtplib
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText

import pandas as pd

PRED_0230_DIR = "predictions"
PRED_RE_DIR = "predictions_Re0930"


def convert_points_to_8env(points):
    if points < 3000: return "Safety_A"
    elif points < 10000: return "Safety_B"
    elif points < 25000: return "Standard_A"
    elif points < 50000: return "Standard_B"
    elif points < 100000: return "Chaos_A"
    elif points < 200000: return "Chaos_B"
    elif points < 500000: return "Max-Chaos_A"
    else: return "Max-Chaos_B"


def load_results():
    res_dfs = []
    if os.path.exists("past_results_0230.csv"):
        res_dfs.append(pd.read_csv("past_results_0230.csv", dtype={"game_id": str, "Winning_Numbers": str}))
    if os.path.exists("master_results.csv"):
        res_dfs.append(pd.read_csv("master_results.csv", dtype={"game_id": str, "Winning_Numbers": str}))

    df_res = pd.concat(res_dfs, ignore_index=True)
    df_res.columns = [c.strip() for c in df_res.columns]
    df_res["game_id"] = df_res["game_id"].astype(str).str.strip()
    df_res["Points"] = pd.to_numeric(df_res["Points"], errors="coerce")
    return df_res.dropna(subset=["Points"]).drop_duplicates(subset=["game_id"], keep="last")


def send_gmail(subject, body):
    addr = os.environ.get("GMAIL_ADDRESS")
    pw = os.environ.get("GMAIL_APP_PASSWORD")
    if not addr or not pw:
        print("⚠️ GMAIL_ADDRESS / GMAIL_APP_PASSWORD が未設定のため送信スキップ")
        return

    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = addr
    msg["To"] = addr

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(addr, pw)
        server.send_message(msg)
    print("✅ クロス結果（パターンE・F）Gmail送信完了")


def calc_stats(df):
    if df.empty:
        return 0, 0, 0.0, 0.0, 0, 0, 0.0
    cnt = len(df)
    hit = int(df["is_hit"].sum())
    hr = hit / cnt * 100
    env_acc = df["env_match"].mean() * 100
    bet = int(df["bet_cost"].sum())
    ret = int(df["payout"].sum())
    roi = (ret / bet * 100) if bet > 0 else 0.0
    return cnt, hit, hr, env_acc, bet, ret, roi


def main():
    today_jst = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    p0_path = os.path.join(PRED_0230_DIR, f"pred_{today_jst}.csv")
    pr_path = os.path.join(PRED_RE_DIR, f"pred_{today_jst}.csv")

    if not os.path.exists(p0_path) or not os.path.exists(pr_path):
        print(f"ℹ️ 本日（{today_jst}）の予測CSVが揃っていないため終了します。")
        return

    df0 = pd.read_csv(p0_path, dtype={"game_id": str})
    dfr = pd.read_csv(pr_path, dtype={"game_id": str, "box_horses": str, "purchased_combos": str})
    df0["game_id"] = df0["game_id"].astype(str).str.strip()
    dfr["game_id"] = dfr["game_id"].astype(str).str.strip()

    merged = pd.merge(dfr, df0, on="game_id", suffixes=("_re", "_0230"))
    df_f = merged[merged["pred_env_re"] == merged["pred_env_0230"]].sort_values(["place_re", "race_no_re"])

    df_res = load_results()
    res_map = df_res.set_index("game_id")[["Winning_Numbers", "Points"]].to_dict("index")

    rows = []
    for _, r in df_f.iterrows():
        gid = r["game_id"]
        if gid not in res_map:
            continue
        win_nums = str(res_map[gid]["Winning_Numbers"]).strip()
        actual_pts = int(res_map[gid]["Points"])
        actual_env = convert_points_to_8env(actual_pts)
        is_e = (r["category_re"] in ("Safety", "Chaos")) and (r["category_0230"] in ("Safety", "Chaos"))

        combos = [c for c in str(r["purchased_combos_re"]).split(";") if c] if pd.notna(r["purchased_combos_re"]) else []
        trios = {"-".join(sorted(c.split("-"), key=int)) for c in combos}
        is_hit = win_nums in trios

        rows.append({
            "place": r["place_re"],
            "race_no": int(r["race_no_re"]),
            "is_e": is_e,
            "pred_env": r["pred_env_re"],
            "actual_env": actual_env,
            "env_match": r["pred_env_re"] == actual_env,
            "box_str": str(r["box_horses_re"]).replace("-", ",") if pd.notna(r["box_horses_re"]) else "",
            "bet_cost": int(r["bet_cost_re"]),
            "is_hit": is_hit,
            "payout": actual_pts if is_hit else 0,
            "win_nums": win_nums,
            "actual_pts": actual_pts,
        })

    if not rows:
        print(f"ℹ️ {today_jst} のクロス対象レース結果がありません。")
        return

    df_ev = pd.DataFrame(rows)
    df_e = df_ev[df_ev["is_e"]]

    e_cnt, e_hit, e_hr, e_acc, e_bet, e_ret, e_roi = calc_stats(df_e)
    f_cnt, f_hit, f_hr, f_acc, f_bet, f_ret, f_roi = calc_stats(df_ev)

    lines = []
    lines.append(f"📊 PROTO-RAICE クロス結果レポート ({today_jst})")
    lines.append("=" * 54)
    lines.append(f"🔥 パターンE（両方推奨＆一致）: {e_hit}/{e_cnt}的中 ({e_hr:.1f}%) | 環境一致:{e_acc:.1f}%")
    lines.append(f"   投資 {e_bet:,}円 ➔ 回収 {e_ret:,}円 (ROI {e_roi:.1f}%)")
    lines.append("-" * 54)
    lines.append(f"📋 パターンF（全レース＆一致）: {f_hit}/{f_cnt}的中 ({f_hr:.1f}%) | 環境一致:{f_acc:.1f}%")
    lines.append(f"   投資 {f_bet:,}円 ➔ 回収 {f_ret:,}円 (ROI {f_roi:.1f}%)")
    lines.append("=" * 54)
    lines.append("📝 レース別 結果一覧")

    for _, r in df_ev.iterrows():
        tag = "🔥E" if r["is_e"] else "📋F"
        env_mark = "◎" if r["env_match"] else "≠"
        hit_mark = f"🎯的中(+{r['payout']:,}円)" if r["is_hit"] else "×"
        lines.append(
            f"[{r['place']}{r['race_no']:02d}R] {tag} | {r['pred_env']} ➔ {r['actual_env']} [{env_mark}] | "
            f"予想:{r['box_str']} / 結果:{r['win_nums']} ({r['actual_pts']:,}円) | {hit_mark}"
        )

    subject = f"📊 PROTO-RAICE クロス結果 ({today_jst}) E-ROI {e_roi:.1f}% ({e_hit}/{e_cnt}的中)"
    send_gmail(subject, "\n".join(lines))


if __name__ == "__main__":
    main()
