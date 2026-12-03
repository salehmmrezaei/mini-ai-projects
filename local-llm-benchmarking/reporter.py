def report(task_name, model_a, model_b, response_a, response_b, evaluation):
    def extract_metrics(resp):
        total_sec = resp.total_duration / 1e9
        load_sec = resp.load_duration / 1e9
        gen_sec = resp.eval_duration / 1e9
        tok_per_sec = resp.eval_count / gen_sec if gen_sec > 0 else 0.0
        return total_sec, load_sec, tok_per_sec, resp.message.content.strip()

    tot_a, load_a, tps_a, text_a = extract_metrics(response_a)
    tot_b, load_b, tps_b, text_b = extract_metrics(response_b)

    eval_a = evaluation["model_a"]
    eval_b = evaluation["model_b"]

    print(f"\n{'='*60}")
    print(f"TASK: {task_name.upper()}")
    print(f"{'='*60}")
    print(f"{model_a:<22} | Total: {tot_a:.2f}s (Load: {load_a:.2f}s) | {tps_a:.1f} tok/s | Pass: {eval_a['passed']} ({eval_a['note']})")
    print(f"{model_b:<22} | Total: {tot_b:.2f}s (Load: {load_b:.2f}s) | {tps_b:.1f} tok/s | Pass: {eval_b['passed']} ({eval_b['note']})")
    print(f"{'-'*60}")
    print(f"[{model_a} Output]:\n{text_a}\n")
    print(f"[{model_b} Output]:\n{text_b}")
