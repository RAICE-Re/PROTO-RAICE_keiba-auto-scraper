import os
import smtplib
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText

import pandas as pd

PRED_DIR = "predictions"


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
    df_res["date"] = pd.to_datetime(df_res["date"]).dt.strftime("%Y-%m-%d")
    df_res["Points"] = pd.to_numeric(df_res["Points"], errors="coerce")
    df_res = df_res.dropna(subset=["Points"]).drop_duplicates(subset=["game_id"], keep="last")
    return df_res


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
    print("✅ 収支レポートGmail送信完了")


def calc_stats(df):
    cnt = len(df)
    hit = int(df["is_hit"].sum())
    bet = int(df["bet_cost"].sum())
    ret = int(df["payout"].sum())
    roi = (ret / bet * 100) if bet > 0 else 0.0
    hit_rate = (hit / cnt * 100) if cnt > 0 else 0.0
    return cnt, hit, hit_rate, bet, ret, roi


def main():
    # 日本時間の今日の日付を確認（予測CSVがなければスキップ）
    today_jst = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    latest_pred_path = os.path.join(PRED_DIR, f"pred_{today_jst}.csv")
    if not os.path.exists(latest_pred_path):
        print(f"ℹ️ 本日（{today_jst}）の予測CSVがないため終了します。")
        return

    df_pred = pd.read_csv(latest_pred_path, dtype={"game_id": str, "box_horses": str, "purchased_combos": str})
    df_pred["game_id"] = df_pred["game_id"].astype(str).str.strip()
    target_date = str(df_pred["date"].iloc[0])

    df_res = load_results()
    res_map = df_res.set_index("game_id")[["Winning_Numbers", "Points"]].to_dict("index")

    eval_rows = []
    for _, row in df_pred.iterrows():
        g_id = row["game_id"]
        if g_id not in res_map:
            continue

        win_nums = str(res_map[g_id]["Winning_Numbers"]).strip()
        actual_points = int(res_map[g_id]["Points"])
        actual_env = convert_points_to_8env(actual_points)
        env_match = (row["pred_env"] == actual_env)

        box_str = str(row["box_horses"]).replace("-", ",") if pd.notna(row["box_horses"]) else ""
        combos_str = str(row["purchased_combos"]) if pd.notna(row["purchased_combos"]) else ""
        combos = [c for c in combos_str.split(";") if c]
        purchased_trios = {"-".join(sorted(c.split("-"), key=int)) for c in combos}
        is_hit = win_nums in purchased_trios
        payout = actual_points if is_hit else 0

        eval_rows.append({
            "place": row["place"],
            "race_no": int(row["race_no"]),
            "category": row["category"],
            "pred_env": row["pred_env"],
            "actual_env": actual_env,
            "env_match": env_match,
            "confidence": row["confidence"],
            "box_str": box_str,
            "bet_cost": int(row["bet_cost"]),
            "is_hit": is_hit,
            "payout": payout,
            "win_nums": win_nums,
            "actual_points": actual_points,
        })

    if not eval_rows:
        print(f"⚠️ {target_date} のレース結果がまだ揃っていません。")
        return

    df_ev = pd.DataFrame(eval_rows)
    env_acc = df_ev["env_match"].mean() * 100

    lines = []
    lines.append(f"📊 PROTO-RAICE-0230 答え合わせ＆収支レポート ({target_date})")
    lines.append(f"集計対象: {len(df_ev)} / {len(df_pred)} レース | 環境完全一致率: {env_acc:.1f}%")
    lines.append("=" * 54)

    # パターン1：推奨したレースのみで勝負した場合
    lines.append("【1. 推奨レースのみで勝負した場合】")
    for label, sub in [
        ("🔥 堅実枠のみ", df_ev[df_ev["category"] == "Safety"]),
        ("⚡ 大穴枠のみ", df_ev[df_ev["category"] == "Chaos"]),
        ("⚔️ 推奨合算  ", df_ev[df_ev["category"].isin(["Safety", "Chaos"])]),
    ]:
        cnt, hit, hr, bet, ret, roi = calc_stats(sub)
        lines.append(f"  {label}: {hit}/{cnt}的中 ({hr:.1f}%) | 投資 {bet:,}円 ➔ 回収 {ret:,}円 (ROI {roi:.1f}%)")

    # パターン2：各環境のみで勝負した場合
    lines.append("\n【2. 各予測環境のみで勝負した場合（見送り含む）】")
    env_order = ["Safety_A", "Safety_B", "Standard_A", "Standard_B", "Chaos_A", "Chaos_B", "Max-Chaos_A", "Max-Chaos_B"]
    for env in env_order:
        sub = df_ev[df_ev["pred_env"] == env]
        if sub.empty:
            continue
        cnt, hit, hr, bet, ret, roi = calc_stats(sub)
        lines.append(f"  {env:<11}: {hit}/{cnt}的中 | 投資 {bet:,}円 ➔ 回収 {ret:,}円 (ROI {roi:.1f}%)")

    # パターン3：全レースで勝負した場合
    lines.append("\n【3. 全レースで勝負した場合（参考BOX含む）】")
    cnt, hit, hr, bet, ret, roi = calc_stats(df_ev)
    lines.append(f"  全レース合算: {hit}/{cnt}的中 ({hr:.1f}%) | 投資 {bet:,}円 ➔ 回収 {ret:,}円 (ROI {roi:.1f}%)")

    # レース別 予想と結果のズレ一覧
    lines.append("\n" + "=" * 54)
    lines.append("📝 レース別 予想 vs 結果（ズレ確認）")
    for _, r in df_ev.iterrows():
        cat_mark = {"Safety": "🔥堅実", "Chaos": "⚡大穴", "Pass": "⏭️見送"}[r["category"]]
        hit_mark = f"🎯的中(+{r['payout']:,}円)" if r["is_hit"] else "×"
        env_mark = "◎" if r["env_match"] else "≠"
        lines.append(
            f"[{r['place']}{r['race_no']:02d}R] {cat_mark} | {r['pred_env']}({r['confidence']}%) ➔ {r['actual_env']} [{env_mark}] | "
            f"予想:{r['box_str']} / 結果:{r['win_nums']} ({r['actual_points']:,}円) | {hit_mark}"
        )

    rec_df = df_ev[df_ev["category"].isin(["Safety", "Chaos"])]
    _, _, _, _, _, rec_roi = calc_stats(rec_df)
    subject = f"📊 PROTO-RAICE結果 ({target_date}) 推奨ROI {rec_roi:.1f}% / 環境一致 {env_acc:.1f}%"
    send_gmail(subject, "\n".join(lines))


if __name__ == "__main__":
    main()
