#!/bin/bash
#
# Prepares examples/deepspeech2/train.py's and test.py's run. The project's setup.sh runs first and
# extracts LibriSpeech and writes each subset's transcripts.tsv. Runs from any directory ($PYTHON
# names the entry's interpreter).
#
# Outputs:
#   $LIBRISPEECH_DIR/deepspeech2-config.yml   examples/deepspeech2/config.yml with its H:/ dataset
#        paths replaced by bounded lists and its D:/ output prefix by ./my_train/deepspeech2 (in this
#        project's .gitignore). Training-time writes are off except one checkpoint at the end of the
#        bounded epoch, which test.py loads after train.py in the same run. Bounded: 1 epoch (shipped:
#        20) over the first 200 train-clean-100 utterances, i.e. 50 steps at batch 4, evaluated on the
#        first 20 dev-clean utterances. test.py decodes the first 20 test-clean utterances greedily:
#        beam_width is 0 (shipped: 500), since a beam search over the full vocabulary without a
#        language model only adds time.
#   $LIBRISPEECH_DIR/LibriSpeech/{train-clean-100,dev-clean}/transcripts-{200,20}.tsv   those lists
#        (test-clean's transcripts-20.tsv comes from the project's setup.sh)
#   ctc_decoders, installed editable into $PYTHON's environment from $CTC_DECODERS_DIR (default
#        ~/.cache/python-subjects/build/ctc_decoders-7e4a512), outside this checkout: the arms' mint
#        analyzes every file under the subject, ignored ones included, so a build here would add the
#        decoder's own Python (swig_decoders.py and the rest) to the subject's functions. A
#        ctc_decoders that imports from inside this checkout is rebuilt there. CtcModel.recognize
#        decodes through ctc_decoders.ctc_greedy_decoder, which is not on PyPI. scripts/install_ctc_decoders.sh clones it and builds it, and so does
#        this, but at pinned sources:
#          usimarit/ctc_decoders 7e4a512, kpu/kenlm 4cb443e, progschj/ThreadPool 9a42ec1 and
#          openfst-1.6.3 (sha256 checked).
#        Building it needs swig and the Boost headers on the machine (Ubuntu: libboost-all-dev swig),
#        which this checks for rather than installs. Editable, so the venv lock is unaffected: pip
#        freeze lists it as `-e`, which locks leave out.
# Idempotent: existing lists and a ctc_decoders that imports are kept.

set -euo pipefail
# setup_subject.sh runs a test-level setup.sh from the entry's own directory; the paths below are the
# project root's.
cd "$(dirname "$0")/../.."

PYTHON="${PYTHON:-python3.10}"
LIBRISPEECH_DIR="${LIBRISPEECH_DIR:-$HOME/.cache/python-subjects/assets/librispeech}"
L="$LIBRISPEECH_DIR/LibriSpeech"

for spec in train-clean-100:200 dev-clean:20; do
	subset=${spec%%:*} n=${spec##*:}
	out="$L/$subset/transcripts-$n.tsv"
	[[ -s $out ]] || { head -n $((n + 1)) "$L/$subset/transcripts.tsv" > "$out.partial" && mv "$out.partial" "$out"; }
done

config="$LIBRISPEECH_DIR/deepspeech2-config.yml"
sed -e "s|H:/MLDL/Datasets/ASR/Raw/LibriSpeech/train-clean-100/transcripts.tsv|$L/train-clean-100/transcripts-200.tsv|" \
	-e "s|H:/MLDL/Datasets/ASR/Raw/LibriSpeech/dev-clean/transcripts.tsv|$L/dev-clean/transcripts-20.tsv|" \
	-e "s|H:/MLDL/Datasets/ASR/Raw/LibriSpeech/test-clean/transcripts.tsv|$L/test-clean/transcripts-20.tsv|" \
	-e "s|D:/Models/local/deepspeech2/|./my_train/deepspeech2/|" \
	-e "s|^\(  beam_width:\) 500$|\1 0|" \
	-e "s|^\(      histogram_freq:\) 1$|\1 0|" \
	-e "s|^\(      write_graph:\) True$|\1 False|" \
	-e "s|^\(      write_images:\) True$|\1 False|" \
	-e "s|^\(      profile_batch:\) 2$|\1 0|" \
	-e "s|^    num_epochs: 20$|    num_epochs: 1|" \
	examples/deepspeech2/config.yml > "$config.partial"
if grep -qE '(H|D):/' "$config.partial" || ! grep -q '^    num_epochs: 1$' "$config.partial" \
	|| ! grep -q '^  beam_width: 0$' "$config.partial" || ! grep -q '^      save_freq: epoch$' "$config.partial"; then
	echo "examples/deepspeech2/setup.sh: examples/deepspeech2/config.yml did not take the harness's form." >&2
	exit 1
fi
mv "$config.partial" "$config"

if ! "$PYTHON" -c 'import os, sys, ctc_decoders
sys.exit(os.path.realpath(ctc_decoders.__file__).startswith(os.path.realpath(".") + os.sep))' 2>/dev/null; then
	command -v swig >/dev/null && [[ -d /usr/include/boost ]] || {
		echo "examples/deepspeech2/setup.sh: building ctc_decoders needs swig and the Boost headers (Ubuntu: apt install libboost-all-dev swig)." >&2
		exit 1
	}
	d="${CTC_DECODERS_DIR:-$HOME/.cache/python-subjects/build/ctc_decoders-7e4a512}"
	pin() {   # <dir> <url> <commit>
		[[ -d $1/.git ]] || git clone -q "$2" "$1"
		git -C "$1" checkout -q "$3"
	}
	mkdir -p "$(dirname "$d")"
	pin "$d" https://github.com/usimarit/ctc_decoders.git 7e4a512372a612aa2662badacb4eb3841f6a48bb
	pin "$d/kenlm" https://github.com/kpu/kenlm.git 4cb443e60b7bf2c0ddf3c745378f76cb59e254e5
	pin "$d/ThreadPool" https://github.com/progschj/ThreadPool.git 9a42ec1329f259a5f4881a291db1dcb8f2ad9040
	if [[ ! -d $d/openfst-1.6.3 ]]; then
		curl -fsSL -o "$d/openfst-1.6.3.tar.gz" https://www.openfst.org/twiki/pub/FST/FstDownload/openfst-1.6.3.tar.gz
		echo "5c28b6ccd017fc6ff94ebd0c73ed8ab37d48f563dab1c603856fb05bc9333d99  $d/openfst-1.6.3.tar.gz" | sha256sum -c --quiet
		tar -xzf "$d/openfst-1.6.3.tar.gz" -C "$d"
	fi
	"$PYTHON" -m pip install -q --no-deps --no-build-isolation -e "$d"
	"$PYTHON" -c 'import os, sys, ctc_decoders
sys.exit(os.path.realpath(ctc_decoders.__file__).startswith(os.path.realpath(".") + os.sep))'
fi
