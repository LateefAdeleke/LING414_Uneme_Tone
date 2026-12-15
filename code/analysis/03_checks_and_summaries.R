# Descriptive synthesis and explicitly exploratory cluster-robust baseline check.
if(.Platform$OS.type=="windows")Sys.setlocale("LC_CTYPE","English_United States.utf8")
args<-commandArgs(trailingOnly=TRUE);out<-if(length(args))args[1] else "outputs/phase7_models_v1";lib<-if(length(args)>1)args[2] else .libPaths()[1]
.libPaths(c(normalizePath(lib),.libPaths()));suppressPackageStartupMessages({library(lme4);library(ggplot2)})
read<-function(n)read.csv(file.path(out,paste0(n,".csv")),check.names=FALSE,stringsAsFactors=FALSE)
write<-function(x,n)write.csv(x,file.path(out,paste0(n,".csv")),row.names=FALSE,fileEncoding="UTF-8")
datasets<-readRDS(file.path(out,"analysis_inputs.rds"));selected<-readRDS(file.path(out,"selected_models.rds"));contrasts<-read("selected_model_contrasts")
checks<-list();robust<-list();minority<-list()
for(name in names(datasets)){
 d<-datasets[[name]];m<-selected[[name]]$model;beta<-if(inherits(m,"merMod"))fixef(m) else coef(m)
 expected<-c(beta['originL'],beta['originL']+beta['originL:positionS2'],beta['originL:positionS2'])
 got<-contrasts$estimate[contrasts$analysis==name]
 checks[[name]]<-data.frame(check=paste(name,"emmeans_contrasts_match_coefficients"),passed=max(abs(expected-got))<1e-8)
 # CR1 lexical-cluster sandwich for the baseline LM, not the mixed model.
 # Added after residual checks; approximate with few clusters, not a replacement confirmatory method.
 lmfit<-readRDS(file.path(out,"models",paste0(name,"_baseline.rds")))
 X<-model.matrix(lmfit);e<-resid(lmfit);bread<-solve(crossprod(X));cluster<-d$lexical_item_id;G<-nlevels(cluster);n<-nrow(X);p<-ncol(X)
 scores<-rowsum(X*as.numeric(e),cluster,reorder=FALSE);V<-G/(G-1)*(n-1)/(n-p)*bread%*%crossprod(scores)%*%bread
 W<-matrix(0,3,p,dimnames=list(c("S1_L_minus_H","S2_L_minus_H","interaction_S2_minus_S1"),colnames(X)))
 W[1,'originL']<-1;W[2,c('originL','originL:positionS2')]<-1;W[3,'originL:positionS2']<-1
 est<-as.vector(W%*%coef(lmfit));se<-sqrt(diag(W%*%V%*%t(W)));df<-G-1
 robust[[name]]<-data.frame(analysis=name,contrast=rownames(W),estimate=est,SE_CR1=se,df=df,lower.CL=est-qt(.975,df)*se,upper.CL=est+qt(.975,df)*se,p.value=2*pt(-abs(est/se),df),lexical_clusters=G,method="Exploratory baseline LM lexical-cluster CR1; t(G-1); small-cluster approximation")
}
gab<-datasets$GAB
for(pos in c("S1","S2")){
 ori<-if(pos=="S1")"L" else "H";z<-gab[gab$position==pos & gab$origin==ori,]
 for(item in unique(z$lexical_item_id)){q<-z[z$lexical_item_id==item,];minority[[length(minority)+1]]<-data.frame(position=pos,origin=ori,lexical_item_id=as.character(item),n=nrow(q),group_total=nrow(z),share=nrow(q)/nrow(z))}
}
write(do.call(rbind,robust),"exploratory_baseline_cluster_CR1");write(do.call(rbind,minority),"GAB_minority_lexical_support")
ranges<-list()
for(type in c("GAB_leave_one_lexical_item_out","GAB_minority_pair_deletions")){
 x<-read(type)
 for(ct in unique(x$contrast)){
  z<-x[x$contrast==ct,];valid<-z[z$converged & !z$singular,]
  ranges[[length(ranges)+1]]<-data.frame(check=type,contrast=ct,refits=nrow(z),n_converged=sum(z$converged),n_singular=sum(z$singular),min_estimate_all=min(z$estimate),max_estimate_all=max(z$estimate),min_estimate_nonsingular=min(valid$estimate),max_estimate_nonsingular=max(valid$estimate),CIs_excluding_zero_all=sum(z$lower.CL>0 | z$upper.CL<0),min_CI_lower=min(z$lower.CL),max_CI_upper=max(z$upper.CL))
 }
}
write(do.call(rbind,ranges),"influence_sensitivity_summary")
stopifnot(nrow(read("GAB_leave_one_lexical_item_out"))==45,nrow(read("GAB_minority_pair_deletions"))==27)
weights<-read("contrast_support_weights");stopifnot(all(weights$H_n>0),all(weights$L_n>0))
ss<-aggregate(weight~analysis+model+position,weights,sum);stopifnot(max(abs(ss$weight-1))<1e-10)
checks[[length(checks)+1]]<-data.frame(check="All contrast weights use both-origin cells and sum to 1",passed=TRUE)
checks[[length(checks)+1]]<-data.frame(check="LOLO 15 lexical items and nine minority-pair deletions complete",passed=TRUE)
checks<-do.call(rbind,checks);stopifnot(all(checks$passed));write(checks,"numerical_validation_checks")
plot<-ggplot(contrasts,aes(estimate,analysis,color=analysis))+geom_vline(xintercept=0,lty=2)+geom_errorbar(aes(xmin=lower.CL,xmax=upper.CL),orientation="y",width=.15)+geom_point(size=2)+facet_wrap(~contrast,scales="free_y")+theme_bw()+labs(x="Adjusted difference (semitones), 95% CI",y="Analysis",title="Origin contrasts: L minus H; interaction is S2 minus S1")+theme(legend.position="none")
ggsave(file.path(out,"figures","adjusted_contrasts.png"),plot,width=12,height=4,dpi=160)
lo<-read("GAB_leave_one_lexical_item_out")
plot<-ggplot(lo,aes(estimate,reorder(omitted_lexical_item,estimate),color=singular))+geom_vline(xintercept=0,lty=2)+geom_errorbar(aes(xmin=lower.CL,xmax=upper.CL),orientation="y",width=.1)+geom_point()+facet_wrap(~contrast)+theme_bw()+labs(x="Adjusted contrast (ST), 95% CI",y="Omitted lexical item",title="GAB leave-one-lexical-item-out sensitivity")
ggsave(file.path(out,"figures","GAB_LOLO.png"),plot,width=13,height=7,dpi=150)
print(do.call(rbind,ranges));print(do.call(rbind,robust));print(do.call(rbind,minority))
capture.output(sessionInfo(),file=file.path(out,"sessionInfo_final.txt"))
