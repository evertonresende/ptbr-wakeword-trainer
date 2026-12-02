"""Acerto por falante num stream (val|test), com o limiar/paciência escolhidos na validação. Uso: python diag.py val|test"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ww


def event_texts(d, events):
    """O texto gravado de cada fala, na ordem dos eventos, ou None quando o cache não o tem.

    A ordem dos clipes não tem como ser refeita depois do fato: a lista de fundo e os clipes
    do momento mudam a permutação, e dois clipes da mesma voz podem trocar de posição sem
    mudar a sequência de tipos e vozes. Por isso o texto de uma parecida só aparece quando
    veio no mesmo arquivo do stream; num cache anterior a isso ele fica indisponível, e as
    vozes gravadas nos eventos continuam valendo.
    """
    if "texts" not in d.files:
        return None
    texts = json.loads(str(d["texts"]))
    return texts if len(texts) == len(events) else None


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
    texts = event_texts(d, events)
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
            # O cache v1 não gravou voz: não há recorte por voz nem texto a atribuir.
            print("  voz não confirmada (cache v1): recorte por voz e textos das parecidas indisponíveis")
            continue
        hit, tot = per_voice_hits(events, trig)
        for who in sorted({e[3] for e in events}):
            print(f"  {who:28} palavra {hit[('pos', who)]:3}/{tot[('pos', who)]:3} = {hit[('pos', who)] / max(tot[('pos', who)], 1) * 100:5.1f}%"
                  f"   parecidas {hit[('neg', who)]:3}/{tot[('neg', who)]:3}")
        if texts is None:
            print("  textos das parecidas indisponíveis (o cache não gravou o texto de cada fala)")
        elif (thr, pat) == (pick["thr"], pick["patience"]):  # quais parecidas disparam (só no ponto escolhido)
            fired, seen = collections.Counter(), collections.Counter()
            for (kind, a, b, _), w in zip(events, texts):
                if kind == "neg":
                    seen[w] += 1
                    fired[w] += bool(((trig >= a) & (trig <= b + 1.0)).any())
            print("  parecidas que dispararam:", ", ".join(f"{w} {fired[w]}/{seen[w]}" for w, _ in fired.most_common() if fired[w]) or "nenhuma")
