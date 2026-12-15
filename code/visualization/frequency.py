from pathlib import Path
import csv,sys,collections
f=Path(sys.argv[1])
r=list(csv.DictReader(f.open(encoding='utf-8-sig')))
c={(x['modifier_type'],x['position'],x['origin']):int(x['Freq']) for x in r if x['speaker_id']=='GAB'}
assert sum(c.values())==220
s=r'''\begin{figure}[ht]\centering
\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrr@{}}\toprule
&\multicolumn{2}{c}{S1}&\multicolumn{2}{c}{S2}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Modifier&H&L&H&L\\\midrule
'''
for m,label in [('possessive','Possessive'),('demonstrative','Demonstrative'),('adjective','Adjective'),('quantifier_many','Many')]:
 vals=[c[m,t,o] for t in ['S1','S2'] for o in 'HL']
 s+=label+''.join(r'&\colorbox[rgb]{%.3f,%.3f,%.3f}{\makebox[1.6em]{%d}}'%(1-.52*n/39,1-.18*n/39,1-.12*n/39,n) for n in vals)+r'\\'+'\n'
s+=r'''\bottomrule\end{tabular}
\caption{Vowel counts by origin in GAB Design C. Darker cells indicate more observations on a common scale. H and L refer to lexical origin.}\label{fig:counts}
\end{figure}'''
Path(sys.argv[2]).write_text(s,encoding='utf8')
