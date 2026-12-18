import itertools
import os
import smtplib
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText

import pandas as pd

PRED_0230_DIR = "predictions"
PRED_RE_DIR = "predictions_Re0930"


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
    print("✅ クロス予想（パターンE・F）Gmail送信完了")


def get_excluded_combos(box_horses_str, purchased_str):
    if pd.isna(box_horses_str) or not str(box_horses_str).strip():
        return []
    horses = [h.strip() for h in str(box_horses_str).split("-") if h.strip()]
    purchased = set(c.strip() for c in str(purchased_str).split(";") if c.strip()) if pd.notna(purchased_str) else set()
    all_perms = [f"{p[0]}-{p[1]}-{p[2]}" for p in itertools.permutations(horses, 3)]
    return [c for c in all_perms if c not in purchased]


def main():
    today_jst = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    p0_path = os.path.join(PRED_0230_DIR, f"pred_{today_jst}.csv")
    pr_path = os.path.join(PRED_RE_DIR, f"pred_{today_jst}.csv")

    if not os.path.exists(p0_path) or not os.path.exists(pr_path):
        print(f"ℹ️ 本日（{today_jst}）の0230またはRe0930の予測CSVが揃っていないため終了します。")
        return

    df0 = pd.read_csv(p0_path, dtype={"game_id": str, "box_horses": str, "purchased_combos": str})
    dfr = pd.read_csv(pr_path, dtype={"game_id": str, "box_horses": str, "purchased_combos": str})
    df0["game_id"] = df0["game_id"].astype(str).str.strip()
    dfr["game_id"] = dfr["game_id"].astype(str).str.strip()

    merged = pd.merge(dfr, df0, on="game_id", suffixes=("_re", "_0230"))
    merged = merged.sort_values(["place_re", "race_no_re"]).reset_index(drop=True)

    # パターンF：環境名が完全一致
    df_f = merged[merged["pred_env_re"] == merged["pred_env_0230"]].copy()
    # パターンE：両方推奨（Safety/Chaos）かつ環境名が完全一致
    df_e = df_f[
        df_f["category_re"].isin(["Safety", "Chaos"]) &
        df_f["category_0230"].isin(["Safety", "Chaos"])
    ].copy()

    e_cost = int(df_e["bet_cost_re"].sum()) if not df_e.empty else 0
    f_cost = int(df_f["bet_cost_re"].sum()) if not df_f.empty else 0

    lines = []
    lines.append(f"🎯 PROTO-RAICE クロス予想 ({today_jst})")
    lines.append("（0230 × Re0930 環境完全一致ピックアップ / 買い目はRe0930基準）")
    lines.append("=" * 54)
    lines.append(f"🔥 パターンE（両方推奨＆環境一致）: {len(df_e)}R / 合計 {e_cost:,}円")
    lines.append(f"📋 パターンF（全レース＆環境一致）: {len(df_f)}R / 参考合計 {f_cost:,}円")
    lines.append("=" * 54)

    lines.append("\n【🔥 パターンE：勝負レース一覧】")
    if df_e.empty:
        lines.append("  ※本日は該当レースがありません（完全見送り）")
    else:
        for _, r in df_e.iterrows():
            cat_label = "🔥 堅実枠" if r["category_re"] == "Safety" else "⚡ 大穴枠"
            box_str = str(r["box_horses_re"]).replace("-", ", ")
            pts = int(r["bet_points_re"])
            cost = int(r["bet_cost_re"])
            excluded = get_excluded_combos(r["box_horses_re"], r["purchased_combos_re"])

            lines.append(f"\n[{r['place_re']} {int(r['race_no_re']):02d}R] {cat_label} | 一致環境: {r['pred_env_re']}")
            lines.append(f"  確信度: Re0930={r['confidence_re']}% / 0230={r['confidence_0230']}%")
            lines.append(f"  買い目BOX: [{box_str}] ➔ {pts}点 ({cost:,}円)")
            if excluded:
                lines.append(f"  ✂️ JRA除外リスト ({len(excluded)}点):")
                for i in range(0, len(excluded), 6):
                    lines.append("     " + " / ".join(excluded[i:i+6]))

    # パターンFのうち、E以外の参考レース
    df_f_only = df_f[~df_f["game_id"].isin(set(df_e["game_id"]))]
    lines.append("\n" + "=" * 54)
    lines.append("【📋 パターンF（E以外の環境一致・参考一覧）】")
    if df_f_only.empty:
        lines.append("  ※該当なし")
    else:
        for _, r in df_f_only.iterrows():
            box_str = str(r["box_horses_re"]).replace("-", ", ")
            lines.append(
                f"  [{r['place_re']}{int(r['race_no_re']):02d}R] {r['pred_env_re']} "
                f"(Re:{r['category_re']} {r['confidence_re']}% / 0230:{r['category_0230']} {r['confidence_0230']}%) "
                f"| 参考BOX:[{box_str}] ({int(r['bet_points_re'])}点)"
            )

    subject = f"🎯 PROTO-RAICE クロス予想 ({today_jst}) パターンE:{len(df_e)}R ({e_cost:,}円)"
    send_gmail(subject, "\n".join(lines))


if __name__ == "__main__":
    main()
