# Phase 7 preflight: predictor structure and reliability only; no outcome model.
if (.Platform$OS.type=="windows") Sys.setlocale("LC_CTYPE","English_United States.utf8")
args <- commandArgs(trailingOnly=TRUE)
out <- if (length(args)) args[1] else "outputs/phase7_models_v1"
read_input <- function(name) {
 d <- read.csv(file.path(out,name),check.names=FALSE,fileEncoding="UTF-8-BOM",stringsAsFactors=FALSE)
 d$origin <- factor(d$tone_origin,levels=c("H","L"))
 d$position <- factor(toupper(d$tbu_normalized),levels=c("S1","S2","S3","S4"))
 d$modifier_type <- factor(d$grammatical_family)
 d$speaker_id <- factor(d$speaker_id)
 d$lexical_item_id <- factor(d$lexical_item_id)
 d$word_token_id <- factor(d$word_token_id)
 d$recording_id <- factor(d$recording_id)
 # Alias of existing calibrated semitones, explicitly authorized in chat.
 d$central_ST <- d$central_ST_re_1Hz
 d
}
# --sample uses only the instructor extract. No imputation of private QC fields.
sample_mode <- "--sample" %in% args
if(sample_mode) {
 if(dir.exists(out) || !dir.create(out,recursive=TRUE)) stop("Choose a fresh output directory")
 d <- read.csv("data/processed/annotated_GAB_220.csv",fileEncoding="UTF-8-BOM",stringsAsFactors=FALSE)
 for(k in c("speaker_id","word_token_id","lexical_item_id","modifier_type","recording_id","origin","position")) d[[k]] <- factor(d[[k]])
 d$central_f0_hz <- d$mean_central_hz
 stopifnot(nrow(d)==220, nlevels(d$lexical_item_id)==15, nlevels(d$word_token_id)==125,
           all(d$speaker_id=="GAB"), identical(levels(d$origin),c("H","L")),
           identical(as.vector(table(d$origin,d$position)),c(84L,25L,11L,100L)))
 datasets <- list(GAB=d)
} else {
C <- read_input("input_Design_C.csv"); B <- read_input("input_Design_B.csv")
datasets <- list(GAB=droplevels(subset(C,speaker_id=="GAB" & position %in% c("S1","S2"))),All_C=droplevels(subset(C,position %in% c("S1","S2"))),All_B=droplevels(subset(B,position %in% c("S1","S2"))))
stopifnot(nrow(datasets$GAB)==220,nrow(datasets$All_C)==265,nrow(datasets$All_B)==320)
stopifnot(identical(unname(as.vector(table(datasets$GAB$origin,datasets$GAB$position))),c(84L,25L,11L,100L)))
stopifnot(sum(datasets$All_C$origin=="H")==106,sum(datasets$All_C$origin=="L")==159)
}
saveRDS(datasets,file.path(out,"analysis_inputs.rds"))
counts <- matrices <- replication <- quality <- list()
for (name in names(datasets)) {
 d <- datasets[[name]]
 stopifnot(!anyDuplicated(d$vowel_id),all(is.finite(d$central_ST)),sample_mode || all(tolower(d$primary_candidate)=="true"),sample_mode || all(tolower(d$analysis_excluded_any_manual)=="false"),all(d$f0_qc_flags=="no_automatic_flags_not_validation"))
 write.csv(d,file.path(out,paste0("analysis_",name,".csv")),row.names=FALSE,fileEncoding="UTF-8")
 for (pos in levels(d$position)) for (ori in levels(d$origin)) {
  z <- subset(d,position==pos & origin==ori)
  counts[[length(counts)+1]] <- data.frame(analysis=name,position=pos,origin=ori,n=nrow(z),lexical_items=length(unique(z$lexical_item_id)),word_tokens=length(unique(z$word_token_id)),recordings=length(unique(z$recording_id)))
 }
 for (g in c("lexical_item_id","word_token_id","recording_id")) {
  tt <- table(d[[g]])
  replication[[length(replication)+1]] <- data.frame(analysis=name,group=g,levels=length(tt),singletons=sum(tt==1),min_n=min(tt),max_n=max(tt),median_n=median(tt))
 }
 f <- if(name=="GAB") ~origin*position+modifier_type else ~origin*position+modifier_type+speaker_id
 X <- model.matrix(f,d); sv <- svd(X)$d; rank <- qr(X)$rank
 Xs <- X; Xs[,-1] <- scale(Xs[,-1]); cond <- kappa(Xs,exact=TRUE)
 matrices[[name]] <- data.frame(analysis=name,n=nrow(d),columns=ncol(X),rank=rank,deficiency=ncol(X)-rank,scaled_condition_number=cond,formula=paste(deparse(f),collapse=""))
 write.csv(X,file.path(out,paste0("fixed_matrix_",name,".csv")),row.names=FALSE)
 write.csv(as.data.frame(xtabs(~origin+position+modifier_type+speaker_id,d)),file.path(out,paste0("support_cells_",name,".csv")),row.names=FALSE)
 if(!sample_mode) quality[[name]] <- data.frame(analysis=name,missing_outcomes=sum(!is.finite(d$central_ST)),existing_QC_flags=sum(d$f0_qc_flags!="no_automatic_flags_not_validation"),central_coverage_min=min(d$voiced_fraction_central),whole_coverage_min=min(d$voiced_fraction_full),abrupt_jumps=sum(d$n_jumps_gt4st>0),octave_jumps=sum(d$n_octave_jumps_10to14st>0))
}
write.csv(do.call(rbind,counts),file.path(out,"preflight_group_counts.csv"),row.names=FALSE)
write.csv(do.call(rbind,matrices),file.path(out,"preflight_matrix_diagnostics.csv"),row.names=FALSE)
write.csv(do.call(rbind,replication),file.path(out,"preflight_replication.csv"),row.names=FALSE)
if(!sample_mode) write.csv(do.call(rbind,quality),file.path(out,"preflight_quality.csv"),row.names=FALSE)
print(do.call(rbind,counts));print(do.call(rbind,matrices));print(do.call(rbind,replication))

# Phase 11 rank check, with and without item-by-position indicators.
d <- datasets$GAB
rank_checks <- lapply(list(~lexical_item_id+position+modifier_type,
                           ~lexical_item_id*position+modifier_type),function(f) {
  x <- model.matrix(f,d)
  origin <- as.integer(d$origin=="L")
  data.frame(design=deparse(f),base=qr(x)$rank,with_origin=qr(cbind(x,origin))$rank,
             with_interaction=qr(cbind(x,origin,origin*(d$position=="S2")))$rank)
})
write.csv(do.call(rbind,rank_checks),file.path(out,"GAB_rank.csv"),row.names=FALSE)
