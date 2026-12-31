#!/bin/bash
# Temporary: run the notebooks of one shard with the old and the new packages and show
# what differs in the printed results. compare/run.sh <shard> <shards>
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=$RUNNER_TEMP/cmp; mkdir -p $W/old $W/new $W/out
cp Project.toml $W/new/; git show origin/main:Project.toml > $W/old/Project.toml 2>/dev/null || git show origin/master:Project.toml > $W/old/Project.toml
for d in data; do [ -e $d ] && { ln -s $PWD/$d $W/old/$d; ln -s $PWD/$d $W/new/$d; }; done
for v in old new; do julia --project=$W/$v -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' > $W/$v.log 2>&1 || { tail -40 $W/$v.log; exit 1; }; done
diff <(sed -n '/^\[\[/,$p' $W/old/Manifest.toml) <(sed -n '/^\[\[/,$p' $W/new/Manifest.toml) | grep version
one() { IFS='|' read -r v n <<< "$1"; b=$(basename "$n" .jl); s=$(date +%s)
  timeout 7200 julia --project=$W/$v compare/drive.jl $W/$v "$n" "$W/out/$b.$v" > "$W/out/$b.$v.log" 2>&1; c=$?
  echo "RAN $v exit $c $(( $(date +%s)-s ))s $b"; [ $c = 0 ] || tail -15 "$W/out/$b.$v.log"; }
export -f one; export W
ls notebooks/BW/26* notebooks/BW/27.0[234]* notebooks/BW/29.0[23]* | awk -v i=$1 -v n=$2 'NR % n == i % n' > $W/list
sed 's/^/old|/;p;s/^old/new/' $W/list | xargs -d '\n' -P 2 -I{} bash -c 'one "$1"' _ {}
while read -r n; do b=$(basename "$n" .jl)
  if cmp -s "$W/out/$b.old.txt" "$W/out/$b.new.txt"; then echo "SAME $b"; else echo "DIFF $b"
    diff -U1 "$W/out/$b.old.txt" "$W/out/$b.new.txt" | cut -c1-240 | head -600 | sed 's/^/@@/'; fi; done < $W/list
true
