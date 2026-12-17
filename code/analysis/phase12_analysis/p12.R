Sys.setlocale("LC_CTYPE","English_United States.utf8")
args=commandArgs(TRUE)
root=args[1];out=args[2];if(length(args)>2).libPaths(c(args[3],.libPaths()))
stopifnot(!dir.exists(out));dir.create(out,recursive=T)
library(lmerTest);library(lme4)
p=file.path(root,'phase7_models_v1')
read=function(f)read.csv(f,fileEncoding='UTF-8-BOM',stringsAsFactors=FALSE)
write=function(x,f)write.csv(x,file.path(out,paste0(f,'.csv')),row.names=F,fileEncoding='UTF-8')
old=read(file.path(p,'selected_model_contrasts.csv'))
wide=read(file.path(root,'provisional_full_v1','vowel_f0_wide.csv'))
frames=read(file.path(root,'provisional_full_v1','pitch_frames.csv'))
stopifnot(nrow(wide)==725,!anyDuplicated(wide$vowel_id))
fs=split(frames,frames$vowel_id)
pt=paste0('f0_',seq(20,80,15),'_hz')
x=seq(-1,1,.5);q=.5-x^2
bad=c('v00343','v00561','v00567')
res=diaglist=raw=errs=list()
nms=c('S1_L_minus_H','S2_L_minus_H','interaction_S2_minus_S1')
for(n in c('GAB','All_C','All_B')){
 d=read(file.path(p,paste0('analysis_',n,'.csv')))
 stopifnot(nrow(d)==c(GAB=220,All_C=265,All_B=320)[n],!anyDuplicated(d$vowel_id),all(d$f0_qc_flags=='no_automatic_flags_not_validation'),all(bad%in%d$vowel_id))
 a=wide[match(d$vowel_id,wide$vowel_id),]
 stopifnot(all(a$vowel_id==d$vowel_id),all(a$recording_id==d$recording_id),all(abs(a$vowel_start-d$vowel_start)<1e-6),all(abs(d$central_ST-12*log2(a$mean_central_hz))<1e-7))
 y=12*log2(as.matrix(d[pt]))
 stopifnot(all(is.finite(y)),max(abs(as.matrix(a[pt])-as.matrix(d[pt])))<1e-7)
 d$midpoint=y[,3];d$change=as.vector(y%*%x)*2/sum(x^2);d$bend=as.vector(y%*%q)/sum(q^2)
 dev=y-outer(rowMeans(y),rep(1,5))-outer(d$change/2,x)-outer(d$bend,q)
 raw[[n]]=data.frame(sample=n,d[c('vowel_id','speaker_id','recording_id','origin','position','modifier_type','lexical_item_id','word_token_id','central_ST','midpoint','change','bend','voiced_fraction_full','voiced_fraction_central','max_frame_step_st','n_octave_jumps_10to14st','missing_points','f0_qc_flags')],y,unresolved=d$vowel_id%in%bad,frames=sapply(d$vowel_id,function(i)nrow(fs[[i]])),missing_frames=sapply(d$vowel_id,function(i)sum(is.na(fs[[i]]$f0_hz))),max_projection_error=apply(abs(dev),1,max))
 names(raw[[n]])[match(pt,names(raw[[n]]))]=sub('hz','ST',pt)
 for(k in c('midpoint','change','bend')){
 groups=if(n=='All_C' && k=='midpoint') '(1|word_token_id)' else '(1|lexical_item_id)+(1|word_token_id)'
 form=as.formula(paste(k,'~origin*position+modifier_type+',if(n!='GAB')'speaker_id +' else '',groups))
 runs=c('full','omit3',paste0('item:',unique(d$lexical_item_id)),paste0('rec:',unique(d$recording_id)))
 for(run in runs){
 z=d
 if(run=='omit3')z=d[!d$vowel_id%in%bad,]
 if(startsWith(run,'item:'))z=d[d$lexical_item_id!=substring(run,6),]
 if(startsWith(run,'rec:'))z=d[d$recording_id!=substring(run,5),]
 id=paste(n,k,run,sep='/')
 warn=character()
 tryCatch({
 stopifnot(all(table(factor(z$origin,levels=c('H','L')),factor(z$position,levels=c('S1','S2')))>0))
 fit=withCallingHandlers(suppressMessages(lmerTest::lmer(form,z,REML=T,control=lmerControl(optimizer='bobyqa',check.rankX='stop.deficient'))),warning=function(w){warn<<-c(warn,conditionMessage(w));invokeRestart('muffleWarning')})
 sing=isSingular(fit);msg=fit@optinfo$conv$lme4$messages
 conv=fit@optinfo$conv$opt==0 && !any(!grepl('singular',msg))
 rr=resid(fit);std=rr/sigma(fit)
 vc=as.data.frame(VarCorr(fit))
 diaglist[[id]]=data.frame(sample=n,outcome=k,run,n=nrow(z),formula=paste(deparse(form),collapse=''),singular=sing,converged=conv,sd=paste(vc$grp,round(vc$sdcor,5),collapse=' / '),max_abs=max(abs(std)),over3=sum(abs(std)>3),worst=z$vowel_id[which.max(abs(std))],warnings=paste(c(warn,msg),collapse=' '))
 if(run%in%c('full','omit3')){
 saveRDS(fit,file.path(out,paste(n,k,run,'rds',sep='.')))
 errs[[id]]=data.frame(sample=n,outcome=k,run,z[c('vowel_id','origin','position','lexical_item_id','recording_id')],fitted=fitted(fit),residual=rr,scaled=std)
 }
 b=fixef(fit);L=matrix(0,3,length(b),dimnames=list(NULL,names(b)))
 L[1:2,'originL']=1;L[2:3,'originL:positionS2']=1
 tab=do.call(rbind,lapply(1:3,function(j)contest1D(fit,L[j,],confint=T)))
 stopifnot(all(abs(tab[,1]-as.vector(L%*%b))<1e-7))
 res[[id]]=data.frame(sample=n,outcome=k,run,n=nrow(z),contrast=nms,estimate=tab[,1],SE=tab[,2],df=tab[,3],lower=tab[,1]-qt(.975,tab[,3])*tab[,2],upper=tab[,1]+qt(.975,tab[,3])*tab[,2],p=2*pt(-abs(tab[,4]),tab[,3]),singular=sing,converged=conv)
 },error=function(e){cat(id,conditionMessage(e),'\n');if(run=='full')stop(e)})
 }
 cat(n,k,'done\n')
 }}
r=do.call(rbind,res);write(r,'all_refits');write(do.call(rbind,diaglist),'diagnostics');write(do.call(rbind,errs),'residuals');write(do.call(rbind,raw),'measurements')
o=data.frame(sample=old$analysis,outcome='central',run='frozen',n=unname(c(GAB=220,All_C=265,All_B=320)[old$analysis]),contrast=old$contrast,estimate=old$estimate,SE=old$SE,df=old$df,lower=old$lower.CL,upper=old$upper.CL,p=old$p.value,singular=FALSE,converged=TRUE)
write(rbind(o,r[r$run%in%c('full','omit3'),]),'contrasts')
capture.output(sessionInfo(),file=file.path(out,'session.txt'))

