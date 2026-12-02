"""Acerto por falante num stream (val|test), com o limiar/paciência escolhidos na validação. Uso: python diag.py val|test"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ww


def event_speakers(split):
    """Refaz a ordem do build_stream (mesmas chamadas do rng) pra saber quem fala cada evento."""
    rng = np.random.default_rng({"val": 11, "test": 13}[split])
    rng.permutation(ww.speech_files(split, False))
    items = []
    for kind in ("pos", "neg", "sent"):
        _, who = ww.load_clips(ww.path("work", f"clips_{kind}_{split}.npz"))
        items += [(kind, w, j) for j, w in enumerate(who)]  # j: índice da fala no arquivo (pro texto)
    return [items[i] for i in rng.permutation(len(items))]


def per_voice_hits(events, trig, tol=1.0):
    """Acerto e total por (tipo, voz) nos eventos já normalizados."""
    hit, tot = collections.Counter(), collections.Counter()
    for kind, a, b, voice in events:
        tot[(kind, voice)] += 1
        hit[(kind, voice)] += bool(((trig >= a) & (trig <= b + tol)).any())
    return hit, tot


if __name__ == "__main__":
    import torch
    split = sys.argv[1]
    sys.argv = [sys.argv[0]]
    d = np.load(ww.path("work", f"stream_{split}.npz"))
    events = json.loads(str(d["events"]))
    spk = event_speakers(split)
    assert [k for k, _, _ in spk] == [e[0] for e in events], "ordem dos eventos não bate"
    events = ww.normalize_events(events, [who for _, who, _ in spk])  # cache v1: voz pela ordem dos clipes
    net = ww.build_head()
    net.load_state_dict(torch.load(ww.path("out", "head.pt")))
    net.eval()
    sc, times = ww.batch_scores(net, d["emb"].astype(np.float32), d["times"])
    pick = json.load(open(ww.path("out", "val_pick.json")))["val"] or {"thr": 0.99, "patience": 4}
    for thr, pat in ((pick["thr"], pick["patience"]), (0.9, 3), (0.8, 3)):
        trig = ww.triggers(sc, times, thr, patience=pat)
        hit, tot = per_voice_hits(events, trig)
        r = ww.score_stream(sc, times, events, float(d["hours"]), thr, patience=pat)
        print(f"\n{split} limiar {thr} paciência {pat}: recall {r['recall'] * 100:.1f}%, {r['fa_per_h']:.2f} FA/h, parecidas {r['hard_neg_fired'] * 100:.1f}%")
        for who in sorted({e[3] for e in events}):
            print(f"  {who:28} palavra {hit[('pos', who)]:3}/{tot[('pos', who)]:3} = {hit[('pos', who)] / max(tot[('pos', who)], 1) * 100:5.1f}%"
                  f"   parecidas {hit[('neg', who)]:3}/{tot[('neg', who)]:3}")
        if (thr, pat) == (pick["thr"], pick["patience"]):  # quais parecidas disparam (só no ponto escolhido)
            texts = ww.load_texts(ww.path("work", f"clips_neg_{split}.npz"))
            fired, seen = collections.Counter(), collections.Counter()
            for (kind, a, b, _), (_, _, j) in zip(events, spk):
                if kind == "neg":
                    w = texts[j]
                    seen[w] += 1
                    fired[w] += bool(((trig >= a) & (trig <= b + 1.0)).any())
            print("  parecidas que dispararam:", ", ".join(f"{w} {fired[w]}/{seen[w]}" for w, _ in fired.most_common() if fired[w]) or "nenhuma")
