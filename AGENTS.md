# Regras

- Repo PÚBLICO (decisão do dono, 2026-11-29). Tudo que vai no push fica público: rode os checks 1–4 da T12 (docs/PLAN.md) em `HEAD` antes de todo push. Nunca mude a visibilidade, nunca publique release, pacote nem modelo (GitHub Releases, PyPI, Hugging Face).
- Nenhum nome de empresa, produto, cliente, pessoa, e-mail ou caminho de máquina em código, docs ou commits. Exemplos só genéricos.
- Python primeiro (3.11+; o Colab usa 3.13). Licença Apache 2.0. Siga o idioma que o repo já usa.
- Máquina local compartilhada: 16 GB para várias sessões, sem AVX, e o systemd-oomd mata quem estoura.
  - Local, só: testes, lint e scripts pequenos.
  - PROIBIDO local: síntese de voz em massa, extração de features, treino, inferência de STT/TTS/LLM e download > 500 MB. Isso vai pro Colab.
  - Ambiente Python local: `python3 -m venv .venv && .venv/bin/pip install ...`. Não há uv nem pytest instalados fora da venv.
- Todo comportamento novo tem teste. `.venv/bin/python -m pytest` verde antes de todo commit. O CI roda só testes leves (sem GPU, sem downloads grandes).
- Git: trabalhe na main. Um commit por mudança lógica, mensagem `tipo(escopo): resumo` + o porquê. Não mexa no `git config`: o e-mail noreply já está configurado. Push só quando o orquestrador mandar.
- Segredos (tokens do Colab, do GitHub, de APIs): nunca imprima, grave ou commite.
- Datasets e modelos baixados ficam fora do git (.gitignore). Só fontes com licença comercial, e cada uma vai no THIRD_PARTY.md. Gravação de pessoa real nunca entra no repo.
- Número só junto com a execução que o gerou (comando, data, máquina). O que não rodou fica escrito como "não rodado".
- Dúvida que muda o resultado: devolva ao orquestrador como BLOQUEIO, não chute.
