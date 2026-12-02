"""Acerto por falante num stream (val|test), com o limiar/paciência escolhidos na validação. Uso: python diag.py val|test"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ww


def event_speakers(split):
    """Refaz a ordem do build_stream (mesmas chamadas do rng) pra saber quem fala cada evento.

    A ordem só vale se puder ser confirmada (ver `speakers`): a lista de fundo e os clipes do
    momento mudam a permutação, então uma retomada sozinha pode atribuir a voz errada.
    """
    rng = np.random.default_rng({"val": 11, "test": 13}[split])
    rng.permutation(ww.speech_files(split, False))
    items = []
    for kind in ("pos", "neg", "sent"):
        _, who = ww.load_clips(ww.path("work", f"clips_{kind}_{split}.npz"))
        items += [(kind, w, j) for j, w in enumerate(who)]  # j: índice da fala no arquivo (pro texto)
    return [items[i] for i in rng.permutation(len(items))]


def speakers(split, events):
    """A ordem retomada, ou None quando ela não pode ser confirmada.

    Com a voz gravada em todos os eventos, a retomada se confere contra ela: se a voz de cada
    evento bate, a ordem (e o texto de cada parecida) é a mesma do build_stream. Um cache v1
    não gravou voz nenhuma, então não há contra o que conferir e nada é atribuído.
    """
    if any(e[3] is None for e in events):
        return None
    try:
        spk = event_speakers(split)
    except (FileNotFoundError, ValueError):
        return None
    if [k for k, _, _ in spk] != [e[0] for e in events]:
        return None
    return spk if all(w == e[3] for (_, w, _), e in zip(spk, events)) else None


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
    events = ww.normalize_events(json.loads(str(d["events"])))  # cache v1: sem voz
    spk = speakers(split, events)
    net = ww.build_head()
    net.load_state_dict(torch.load(ww.path("out", "head.pt")))
    net.eval()
    sc, times = ww.batch_scores(net, d["emb"].astype(np.float32), d["times"])
    pick = json.load(open(ww.path("out", "val_pick.json")))["val"] or {"thr": 0.99, "patience": 4}
    for thr, pat in ((pick["thr"], pick["patience"]), (0.9, 3), (0.8, 3)):
        trig = ww.triggers(sc, times, thr, patience=pat)
        r = ww.score_stream(sc, times, events, float(d["hours"]), thr, patience=pat)
        print(f"\n{split} limiar {thr} paciência {pat}: recall {r['recall'] * 100:.1f}%, {r['fa_per_h']:.2f} FA/h, parecidas {r['hard_neg_fired'] * 100:.1f}%")
        if any(e[3] is None for e in events):
            # O cache v1 não gravou voz: sem contra o que conferir a ordem, nada é atribuído.
            print("  voz não confirmada (cache v1): recorte por voz e textos das parecidas indisponíveis")
            continue
        hit, tot = per_voice_hits(events, trig)
        for who in sorted({e[3] for e in events}):
            print(f"  {who:28} palavra {hit[('pos', who)]:3}/{tot[('pos', who)]:3} = {hit[('pos', who)] / max(tot[('pos', who)], 1) * 100:5.1f}%"
                  f"   parecidas {hit[('neg', who)]:3}/{tot[('neg', who)]:3}")
        if spk is None:
            print("  ordem dos eventos não confirmada pelos clipes: textos das parecidas indisponíveis")
        elif (thr, pat) == (pick["thr"], pick["patience"]):  # quais parecidas disparam (só no ponto escolhido)
            texts = ww.load_texts(ww.path("work", f"clips_neg_{split}.npz"))
            fired, seen = collections.Counter(), collections.Counter()
            for (kind, a, b, _), (_, _, j) in zip(events, spk):
                if kind == "neg":
                    w = texts[j]
                    seen[w] += 1
                    fired[w] += bool(((trig >= a) & (trig <= b + 1.0)).any())
            print("  parecidas que dispararam:", ", ".join(f"{w} {fired[w]}/{seen[w]}" for w, _ in fired.most_common() if fired[w]) or "nenhuma")
