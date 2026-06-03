#!/usr/bin/env python3
import argparse
import os
import shutil
import signal
import smtplib
import subprocess
import sys
import time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path


def log(message):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def read_val_losses(run_dir):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    event_files = list(Path(run_dir).glob("events.out.tfevents*"))
    if not event_files:
        return []

    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 100000})
    accumulator.Reload()
    if "val/loss" not in accumulator.Tags().get("scalars", []):
        return []
    return accumulator.Scalars("val/loss")


def early_stop_decision(vals, min_delta, patience):
    best = float("inf")
    best_epoch = None
    wait = 0
    for scalar in vals:
        epoch = scalar.step + 1
        value = scalar.value
        if best - value > min_delta:
            best = value
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
    should_stop = wait >= patience
    return should_stop, best, best_epoch, wait


def process_group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_process_group(pgid, grace_seconds):
    if not process_group_alive(pgid):
        log(f"Process group {pgid} is not running.")
        return
    log(f"Sending SIGTERM to process group {pgid}.")
    os.killpg(pgid, signal.SIGTERM)
    deadline = time.time() + grace_seconds
    while time.time() < deadline:
        if not process_group_alive(pgid):
            log(f"Process group {pgid} exited after SIGTERM.")
            return
        time.sleep(1)
    if process_group_alive(pgid):
        log(f"Process group {pgid} still alive; sending SIGKILL.")
        os.killpg(pgid, signal.SIGKILL)


def send_email(to_addr, subject, body, from_addr):
    msg = EmailMessage()
    msg["To"] = to_addr
    msg["From"] = from_addr
    msg["Subject"] = subject
    msg.set_content(body)

    sendmail = shutil.which("sendmail")
    if sendmail:
        subprocess.run([sendmail, "-t"], input=msg.as_bytes(), check=True)
        return "sent via sendmail"

    mail = shutil.which("mail") or shutil.which("mailx")
    if mail:
        subprocess.run([mail, "-s", subject, to_addr], input=body.encode(), check=True)
        return f"sent via {mail}"

    try:
        with smtplib.SMTP("127.0.0.1", 25, timeout=10) as smtp:
            smtp.send_message(msg)
        return "sent via localhost SMTP"
    except Exception as exc:
        raise RuntimeError(
            "No usable mail backend found. Install/configure sendmail, mail/mailx, "
            "msmtp, or a local SMTP relay."
        ) from exc


def main():
    parser = argparse.ArgumentParser(description="Monitor codec training and stop on early-stopping plateau.")
    parser.add_argument("--run-dir", default="runs/codec_quant")
    parser.add_argument("--process-group", type=int, required=True)
    parser.add_argument("--interval-seconds", type=int, default=1800)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--email-to", default="wubt2002@sjtu.edu.cn")
    parser.add_argument("--email-from", default="codex-monitor@localhost")
    parser.add_argument("--grace-seconds", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    log(
        "Started monitor: "
        f"run_dir={args.run_dir}, pgid={args.process_group}, interval={args.interval_seconds}s, "
        f"min_delta={args.min_delta}, patience={args.patience}, email_to={args.email_to}, "
        f"dry_run={args.dry_run}"
    )

    while True:
        try:
            vals = read_val_losses(args.run_dir)
            if not vals:
                log("No val/loss scalars found yet.")
            else:
                should_stop, best, best_epoch, wait = early_stop_decision(
                    vals, args.min_delta, args.patience
                )
                latest = vals[-1]
                latest_epoch = latest.step + 1
                log(
                    f"latest_epoch={latest_epoch}, latest_val_loss={latest.value:.10g}, "
                    f"best_val_loss={best:.10g} at epoch={best_epoch}, wait={wait}/{args.patience}"
                )
                if should_stop:
                    subject = f"[rf_iclr] Codec early stopped at epoch {latest_epoch}"
                    body = (
                        f"Codec training early-stop condition was met.\n\n"
                        f"Run dir: {Path(args.run_dir).resolve()}\n"
                        f"Process group: {args.process_group}\n"
                        f"Latest epoch: {latest_epoch}\n"
                        f"Latest val/loss: {latest.value:.10g}\n"
                        f"Best val/loss: {best:.10g} at epoch {best_epoch}\n"
                        f"Patience: {args.patience}\n"
                        f"Min delta: {args.min_delta}\n"
                        f"Dry run: {args.dry_run}\n"
                    )
                    if not args.dry_run:
                        stop_process_group(args.process_group, args.grace_seconds)
                    else:
                        log("Dry run: early stop would stop the process group now.")
                    try:
                        result = send_email(args.email_to, subject, body, args.email_from)
                        log(f"Email notification {result}.")
                    except Exception as exc:
                        log(f"Email notification failed: {exc}")
                    return
        except Exception as exc:
            log(f"Monitor check failed: {exc}")

        if args.once:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
