function mtpl_repeat_run(splitFile,output)
%MTPL_REPEAT_RUN Refit training and validation rows after window selection.
% Use mtpl_repeat.py from the repository root for matched split indices.
root=fileparts(fileparts(mfilename('fullpath')));
old=path; restore=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'));
D=load(fullfile(root,'MTPL','sarcos_01.mat'));
P=load(splitFile);
T=numel(D.trSet.X); X=cell(T,1); Y=X;
for t=1:T
    X{t}=[D.trSet.X{t};D.vaSet.X{t};D.teSet.X{t}];
    Y{t}=[D.trSet.Y{t}(:);D.vaSet.Y{t}(:);D.teSet.Y{t}(:)];
end
fid=fopen(output,'w'); assert(fid>0);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['seed,window,val96,val192,initial_obj,final_obj,pre_rmse,rmse,nmse,mae,' ...
             'novel_count,novel_rmse,novel_nmse,novel_mae,fit_s\n']);
opts=struct('init',3,'ridge',.1,'smooth',.05,'nIterOut',2,'nIterIn',5,...
    'nIterGraph',1,'keepStart',true,'absTol',1e-5,'flagEta','line',...
    'localRidge',.003,'maxDirect',0,'cgSteps',4);
windows=[96 192];
for r=1:numel(P.seeds)
    for n=[600 800]
        train=cell(T,1); y=train; query=train; truth=train; novel=train;
        for t=1:T
            i=reshape(P.order(r,t,:),[],1);
            a=i(1:n); b=i(n+1:n+200);
            u=X{t}(a,:); v=X{t}(b,:);
            lo=min(u); scale=max(u)-lo; scale(scale==0)=1;
            train{t}=[(u-lo)./scale,ones(n,1)]';
            query{t}=[(v-lo)./scale,ones(200,1)]';
            y{t}=Y{t}(a);
            truth{t}=Y{t}(b);
            novel{t}=~ismember(v,u,'rows');
        end
        [graph,~,nn]=network_graph(train,query,5,.01);
        if n==600, indices=1:2; else, [~,indices]=min(val); end
        for j=indices
            opts.localWindow=windows(j);
            [theta,s]=Least_MTPL(train,y,graph,2^-10,2^-2,2^-6,11,opts);
            assert(all(isfinite(s.Fval)) && all(diff(s.Fval)<=1e-7));
            pred=network_predict(query,theta,nn);
            [rmse,nmse,mae]=network_metrics(truth,pred);
            if n==600, val(j)=rmse; end %#ok<AGROW>
        end
    end
    pre=network_metrics(truth,network_predict(query,s.initialTheta,nn));
    for t=1:T
        truth{t}=truth{t}(novel{t});
        pred{t}=pred{t}(novel{t});
    end
    [un,un2,un3]=network_metrics(truth,pred);
    record=[double(P.seeds(r)),opts.localWindow,val,s.Fval(1),s.Fval(end),...
        pre,rmse,nmse,mae,sum(cellfun(@numel,truth)),un,un2,un3,s.time];
    fprintf(fid,'%.15g',record(1)); fprintf(fid,',%.15g',record(2:end)); fprintf(fid,'\n');
    if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
    fprintf('Finished seed %d, selected window %d.\n',P.seeds(r),opts.localWindow);
end
end
