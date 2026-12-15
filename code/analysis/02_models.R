# Models and contrasts. Read docs/phase7_plan.md for prespecified decision rules.
if (.Platform$OS.type=="windows") Sys.setlocale("LC_CTYPE","English_United States.utf8")
args <- commandArgs(trailingOnly=TRUE); out <- if(length(args)) args[1] else "outputs/phase7_models_v1"
lib <- if(length(args)>1) args[2] else .libPaths()[1]
.libPaths(c(normalizePath(lib),.libPaths()))
suppressPackageStartupMessages({library(lme4);library(lmerTest);library(emmeans);library(ggplot2)})
set.seed(7417);options(contrasts=c("contr.treatment","contr.poly"))
datasets <- readRDS(file.path(out,"analysis_inputs.rds"))
dir.create(file.path(out,"models"),showWarnings=FALSE);dir.create(file.path(out,"figures"),showWarnings=FALSE)
write_table <- function(x,name) write.csv(x,file.path(out,paste0(name,".csv")),row.names=FALSE,fileEncoding="UTF-8")
logs <- list(); fits <- list(); selection <- list(); allcontrasts <- list(); allcoef <- list(); allvc <- list(); support_tables <- list(); diagnostics <- list(); influence <- list()
fixed_formula <- function(name) if(name=="GAB") "central_ST ~ origin * position + modifier_type" else "central_ST ~ origin * position + modifier_type + speaker_id"
fit_one <- function(d,fixed,groups,label) {
 formula <- as.formula(paste(fixed,if(length(groups)) paste("+",paste(sprintf("(1 | %s)",groups),collapse=" + ")) else ""))
 warn <- character(); err <- ""; retried <- FALSE
 run <- function(optimizer) withCallingHandlers(if(length(groups)) lmer(formula,data=d,REML=TRUE,control=lmerControl(optimizer=optimizer,optCtrl=list(maxfun=200000),check.rankX="stop.deficient")) else lm(formula,data=d),warning=function(w){warn <<- c(warn,conditionMessage(w));invokeRestart("muffleWarning")})
 model <- tryCatch(run("bobyqa"),error=function(e){err <<- conditionMessage(e);NULL})
 # Boundary singularity is a variance-structure issue, not optimizer nonconvergence.
 conv <- function(m) {
  if(is.null(m))return(FALSE)
  if(!inherits(m,"merMod"))return(TRUE)
  messages<-m@optinfo$conv$lme4$messages
  messages<-messages[!grepl("boundary \\(singular\\) fit",messages)]
  length(messages)==0 && all(m@optinfo$conv$opt==0)
 }
 if(length(groups) && !conv(model)) {retried <- TRUE;model <- tryCatch(run("Nelder_Mead"),error=function(e){err <<- conditionMessage(e);NULL})}
 singular <- if(inherits(model,"merMod")) isSingular(model,tol=1e-4) else FALSE
 logs[[length(logs)+1]] <<- data.frame(model=label,n=nrow(d),formula=paste(deparse(formula),collapse=""),converged=conv(model),singular=singular,retried=retried,AIC=if(!is.null(model)) AIC(model) else NA,logLik=if(!is.null(model)) as.numeric(logLik(model)) else NA,warnings=paste(unique(warn),collapse=" | "),error=err)
 list(model=model,groups=groups,converged=conv(model),singular=singular)
}
supported_contrasts <- function(model,d,analysis,label) {
 specs <- if(nlevels(d$speaker_id)>1) ~origin*position*modifier_type*speaker_id else ~origin*position*modifier_type
 em <- emmeans(model,specs,lmer.df="satterthwaite")
 grid <- em@grid; if(!"speaker_id" %in% names(grid)) grid$speaker_id <- levels(d$speaker_id)[1]
 methods <- list(); sizes <- list(); support <- list()
 for(pos in c("S1","S2")) {
  z <- d[d$position==pos,,drop=FALSE]; z$key <- paste(z$speaker_id,z$modifier_type,sep="|")
  cells <- split(z,z$key);cells <- cells[vapply(cells,function(x)all(c("H","L") %in% as.character(x$origin)),logical(1))]
  if(!length(cells)) stop(paste("No supported cells",analysis,pos))
  w <- numeric(nrow(grid)); denom <- sum(vapply(cells,nrow,integer(1)))
  for(key in names(cells)) {
   x <- cells[[key]];weight <- nrow(x)/denom
   for(ori in c("H","L")) {
    at <- which(grid$position==pos & grid$origin==ori & as.character(grid$speaker_id)==as.character(x$speaker_id[1]) & as.character(grid$modifier_type)==as.character(x$modifier_type[1]))
    stopifnot(length(at)==1);w[at] <- if(ori=="L") weight else -weight
   }
   support[[length(support)+1]] <- data.frame(analysis=analysis,model=label,position=pos,speaker=as.character(x$speaker_id[1]),modifier=as.character(x$modifier_type[1]),weight=weight,H_n=sum(x$origin=="H"),L_n=sum(x$origin=="L"),H_lexical=length(unique(x$lexical_item_id[x$origin=="H"])),L_lexical=length(unique(x$lexical_item_id[x$origin=="L"])))
  }
  methods[[paste0(pos,"_L_minus_H")]] <- w
  supported <- do.call(rbind,cells)
  sizes[[pos]] <- c(H_n=sum(supported$origin=="H"),L_n=sum(supported$origin=="L"),H_lexical=length(unique(supported$lexical_item_id[supported$origin=="H"])),L_lexical=length(unique(supported$lexical_item_id[supported$origin=="L"])))
 }
 methods$interaction_S2_minus_S1 <- methods$S2_L_minus_H-methods$S1_L_minus_H
 ct <- as.data.frame(summary(contrast(em,method=methods,adjust="none"),infer=c(TRUE,TRUE)))
 ct$analysis <- analysis;ct$model <- label
 ct$H_n <- c(sizes$S1['H_n'],sizes$S2['H_n'],NA);ct$L_n <- c(sizes$S1['L_n'],sizes$S2['L_n'],NA)
 ct$H_lexical <- c(sizes$S1['H_lexical'],sizes$S2['H_lexical'],NA);ct$L_lexical <- c(sizes$S1['L_lexical'],sizes$S2['L_lexical'],NA)
 ct$p_Holm_two_positions <- c(p.adjust(ct$p.value[1:2],method="holm"),NA)
 list(contrasts=ct,support=do.call(rbind,support))
}
record_model <- function(model,d,analysis,label) {
 fits[[label]] <<- model;saveRDS(model,file.path(out,"models",paste0(label,".rds")))
 ct <- supported_contrasts(model,d,analysis,label);allcontrasts[[label]] <<- ct$contrasts;support_tables[[label]] <<- ct$support
 cf <- as.data.frame(coef(summary(model)));cf$term <- rownames(cf);rownames(cf)<-NULL;cf$model <- label;cf$analysis <- analysis;allcoef[[label]] <<- cf
 if(inherits(model,"merMod")){v<-as.data.frame(VarCorr(model));v$model<-label;allvc[[label]]<<-v}
}
# Fit baseline and lexical-only for transparency, then mechanically simplify a singular full structure.
for(name in names(datasets)) {
 d<-datasets[[name]];fixed<-fixed_formula(name)
 base<-fit_one(d,fixed,character(),paste0(name,"_baseline"));record_model(base$model,d,name,paste0(name,"_baseline"))
 lex<-fit_one(d,fixed,"lexical_item_id",paste0(name,"_lexical"));if(!is.null(lex$model))record_model(lex$model,d,name,paste0(name,"_lexical"))
 groups<-c("lexical_item_id","word_token_id","recording_id");step<-0
 repeat {
  label<-paste0(name,"_structure",step);attempt<-fit_one(d,fixed,groups,label)
  if(!is.null(attempt$model))record_model(attempt$model,d,name,label)
  if(attempt$converged && !attempt$singular)break
  if(!length(groups))stop(paste("No converged model",name))
  if(attempt$converged && attempt$singular) {
   vc<-as.data.frame(VarCorr(attempt$model));vc<-vc[vc$grp!="Residual",];drop<-as.character(vc$grp[which.min(vc$vcov)])
  } else drop<-tail(groups,1)
  groups<-setdiff(groups,drop);step<-step+1
 }
 selection[[name]]<-list(model=attempt$model,label=label,groups=groups,fixed=fixed)
 logs[[length(logs)]]$selected<-TRUE
 # Descriptive diagnostics; no row deletion.
 model<-attempt$model;res<-resid(model);zres<-res/sigma(model)
 zz<-data.frame(vowel_id=d$vowel_id,lexical_item_id=as.character(d$lexical_item_id),position=d$position,origin=d$origin,fitted=fitted(model),residual=res,standardized_conditional_residual=zres)
 write_table(zz,paste0("residuals_",name))
 diagnostics[[name]]<-data.frame(analysis=name,model=label,n=nrow(d),sigma=sigma(model),residual_mean=mean(res),residual_sd=sd(res),max_abs_std_residual=max(abs(zres)),n_abs_std_residual_gt3=sum(abs(zres)>3),singular=attempt$singular,converged=attempt$converged)
 infl<-data.frame(analysis=name,vowel_id=d$vowel_id,lexical_item_id=as.character(d$lexical_item_id),baseline_cooks=cooks.distance(base$model),baseline_leverage=hatvalues(base$model),selected_std_residual=zres);influence[[name]]<-infl
 png(file.path(out,"figures",paste0("diagnostics_",name,".png")),width=1400,height=1000,res=140)
 par(mfrow=c(2,2));plot(fitted(model),res,xlab="Fitted semitones",ylab="Conditional residual",main=paste(name,"residual vs fitted"));abline(h=0,lty=2)
 qqnorm(res,main="Residual normal Q-Q");qqline(res)
 boxplot(res~interaction(d$position,d$origin),xlab="Position.origin",ylab="Residual",main="Residual spread by group")
 plot(fitted(model),sqrt(abs(zres)),xlab="Fitted",ylab="sqrt |standardized residual|",main="Scale-location");dev.off()
 if(inherits(model,"merMod")){png(file.path(out,"figures",paste0("random_effects_QQ_",name,".png")),width=1400,height=500,res=130);re<-ranef(model);par(mfrow=c(1,length(re)));for(g in names(re)){qqnorm(re[[g]][,1],main=g);qqline(re[[g]][,1])};dev.off()}
}
# Data-bound descriptive summaries and plots.
desc<-list();resgroups<-list()
for(name in names(datasets)) {
 d<-datasets[[name]]
 for(key in unique(paste(d$speaker_id,d$position,d$origin,sep="|"))) {
  z<-d[paste(d$speaker_id,d$position,d$origin,sep="|")==key,]
  desc[[length(desc)+1]]<-data.frame(analysis=name,speaker=as.character(z$speaker_id[1]),position=as.character(z$position[1]),origin=as.character(z$origin[1]),n=nrow(z),lexical_items=length(unique(z$lexical_item_id)),mean_ST=mean(z$central_ST),sd_ST=sd(z$central_ST),mean_Hz=mean(z$central_f0_hz),median_Hz=median(z$central_f0_hz))
 }
 zz<-read.csv(file.path(out,paste0("residuals_",name,".csv")))
 for(key in unique(paste(zz$position,zz$origin))) {rr<-zz$residual[paste(zz$position,zz$origin)==key];resgroups[[length(resgroups)+1]]<-data.frame(analysis=name,position_origin=key,n=length(rr),residual_SD=sd(rr),residual_median=median(rr))}
 plot<-ggplot(d,aes(position,central_ST,fill=origin))+geom_boxplot(outlier.shape=NA,position=position_dodge(.75))+geom_point(aes(color=origin),position=position_jitterdodge(jitter.width=.1,dodge.width=.75),alpha=.45,size=1.2)+facet_wrap(~speaker_id)+theme_bw()+labs(title=paste(name,"descriptive calibrated F0"),y="Semitones re 1 Hz (not speaker-normalized)",x="Position")
 ggsave(file.path(out,"figures",paste0("descriptive_",name,".png")),plot,width=10,height=5,dpi=150)
}
# GAB leave-one-lexical-item-out; keep the selected formula fixed.
lolo<-list();gab<-datasets$GAB;sel<-selection$GAB
for(item in levels(gab$lexical_item_id)) {
 d<-droplevels(gab[as.character(gab$lexical_item_id)!=item,]);label<-paste0("LOLO_",item)
 a<-fit_one(d,sel$fixed,sel$groups,label)
 if(!is.null(a$model)) {
  cc<-tryCatch(supported_contrasts(a$model,d,"GAB",label)$contrasts,error=function(e)NULL)
  if(!is.null(cc)){cc$omitted_lexical_item<-item;cc$n_remaining<-nrow(d);cc$singular<-a$singular;cc$converged<-a$converged;lolo[[item]]<-cc}
 }
}
# Minority-group pair deletions are exploratory influence checks, not primary sample changes.
pairs<-list()
for(pos in c("S1","S2")) {
 ori<-if(pos=="S1")"L" else "H";items<-unique(as.character(gab$lexical_item_id[gab$position==pos & gab$origin==ori]));pairlist<-combn(items,2,simplify=FALSE)
 for(items2 in pairlist) {
  d<-droplevels(gab[!as.character(gab$lexical_item_id)%in%items2,]);label<-paste0("minority_pair_",pos,"_",paste(items2,collapse="+"));a<-fit_one(d,sel$fixed,sel$groups,label)
  if(!is.null(a$model)) {
   cc<-tryCatch(supported_contrasts(a$model,d,"GAB",label)$contrasts,error=function(e)NULL)
   if(!is.null(cc)){cc$target_minority_group<-paste(pos,ori);cc$omitted_items<-paste(items2,collapse=";");cc$singular<-a$singular;cc$converged<-a$converged;pairs[[label]]<-cc}
  }
 }
}
# Strict coverage sensitivity, predefined before fitting.
qualitysens<-list()
for(name in names(datasets)) {
 if(!"voiced_fraction_full" %in% names(datasets[[name]])) next
 d<-droplevels(datasets[[name]][datasets[[name]]$voiced_fraction_full>=1-1e-12,]);sel<-selection[[name]];label<-paste0(name,"_full_coverage")
 a<-fit_one(d,sel$fixed,sel$groups,label)
 if(!is.null(a$model)){cc<-supported_contrasts(a$model,d,name,label)$contrasts;cc$n_remaining<-nrow(d);cc$singular<-a$singular;cc$converged<-a$converged;qualitysens[[name]]<-cc;saveRDS(a$model,file.path(out,"models",paste0(label,".rds")))}
}
# Bind differently shaped baseline/mixed coefficient tables safely.
bind_fill<-function(lst){cols<-unique(unlist(lapply(lst,names)));do.call(rbind,lapply(lst,function(x){for(k in setdiff(cols,names(x)))x[[k]]<-NA;x[,cols,drop=FALSE]}))}
write_table(bind_fill(logs),"model_fit_log");write_table(bind_fill(allcoef),"fixed_effect_coefficients");write_table(bind_fill(allvc),"random_effect_variances")
write_table(do.call(rbind,allcontrasts),"all_model_contrasts");write_table(do.call(rbind,support_tables),"contrast_support_weights")
selected<-do.call(rbind,lapply(names(selection),function(n){x<-allcontrasts[[selection[[n]]$label]];x$selected_model<-TRUE;x}))
write_table(selected,"selected_model_contrasts");write_table(do.call(rbind,lolo),"GAB_leave_one_lexical_item_out");write_table(do.call(rbind,pairs),"GAB_minority_pair_deletions")
if(length(qualitysens)) write_table(do.call(rbind,qualitysens),"quality_sensitivity");write_table(do.call(rbind,desc),"speaker_descriptives");write_table(do.call(rbind,resgroups),"residual_group_spread");write_table(do.call(rbind,diagnostics),"diagnostic_summary");write_table(do.call(rbind,influence),"observation_influence")
saveRDS(selection,file.path(out,"selected_models.rds"));capture.output(sessionInfo(),file=file.path(out,"sessionInfo.txt"))
print(selected);print(do.call(rbind,diagnostics))
