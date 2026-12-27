function toy_holdout(method,output,repeats,warmSteps)
%TOY_HOLDOUT Compare parameter blocks on unseen vertices of supplied graphs.
% Retain the author-provided edges from each test vertex to training nodes.
% This conditional prediction task is easier than graph discovery.
% Optional fourth argument: a vector of warm-up lengths, e.g. [0 2].
% All lengths reuse each split. Order alternates to reduce timing bias.
% The main iteration cap is unchanged, so warm steps are additional work.
% fit_s and cpu_s include initialization and warm-up, excluding prediction.
if nargin<2, output=fullfile('results',[lower(method) '_vertices.csv']); end
if nargin<3, repeats=5; end
detail=nargin>=4;
if ~detail, warmSteps=0; end
assert(isnumeric(warmSteps) && isvector(warmSteps) && ~isempty(warmSteps) && isreal(warmSteps) && ...
    all(isfinite(warmSteps)) && all(warmSteps>=0 & warmSteps==fix(warmSteps)));
warmSteps=double(warmSteps(:)');
assert(any(strcmp(method,{'MTPL','MMTPL'})) && isscalar(repeats) && repeats>=1 && repeats==fix(repeats));
root=fileparts(fileparts(mfilename('fullpath')));
old=path; reset=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,method),fullfile(root,'bench'));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
isMTPL=strcmp(method,'MTPL');
if isMTPL, name='toyData.mat'; else, name='toyData_Syn.mat'; end
D=load(fullfile(root,method,name),'data','target','S');
fid=fopen(output,'w'); assert(fid>=0,'Cannot open toy result file.');
closer=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'method,seed,mode,train,test,iterations,initial,final,rmse,nmse,mae');
if detail, fprintf(fid,',warm_steps,warm_best_step,before_warm,warm_s,fit_s,cpu_s'); end
fprintf(fid,'\n');
T=numel(D.data);
for seed=62000:61999+repeats
    rng(seed,'twister');
    X=cell(T,1); Y=X; Q=X; truth=X; edge=X; S=X; keep=[]; offset=1;
    for t=1:T
        n=size(D.data{t},2); p=randperm(n); ntest=round(.2*n);
        test=p(1:ntest); train=p(ntest+1:end);
        X{t}=D.data{t}(:,train); Q{t}=D.data{t}(:,test);
        Y{t}=D.target{t}(train); truth{t}=D.target{t}(test);
        if isMTPL
            S{t}=D.S{t}(train,train); edge{t}=D.S{t}(test,train);
        else
            edge{t}=D.S(offset+test,offset+train);
            keep=[keep,offset,offset+train]; %#ok<AGROW>
            offset=offset+n+1;
        end
        assert(all(sum(edge{t},2)>0),'A held-out vertex has no training neighbors.');
    end
    if ~isMTPL, S=D.S(keep,keep); end
    order=warmSteps;
    if mod(seed,2), order=fliplr(order); end
    for steps=order
        for mode={'full','global','local'}
            opts=struct('mode',mode{1},'nIterOut',40,'nIterIn',30,'warmSteps',steps);
            tick=cputime;
            if isMTPL
                opts.init=2; opts.nIterGraph=2;
                [theta,s]=Least_MTPL(X,Y,S,4,256,64,6,opts);
            else
                opts.init=3;
                [theta,s]=Least_MMTPL(X,Y,S,64,1/16,1/4,opts);
            end
            cpu=cputime-tick;
            assert(s.Fval(1)<=s.warmFval(1)+1e-7);
            assert(all(isfinite(s.Fval)) && all(diff(s.Fval)<=1e-7));
            pred=network_predict(Q,theta,edge);
            [r,u,a]=network_metrics(truth,pred);
            fprintf(fid,'%s,%d,%s,%d,%d,%d,%.15g,%.15g,%.15g,%.15g,%.15g',...
                method,seed,mode{1},sum(cellfun(@numel,Y)),sum(cellfun(@numel,truth)),...
                s.nIter,s.Fval(1),s.Fval(end),r,u,a);
            if detail
                fprintf(fid,',%d,%d,%.15g,%.10g,%.10g,%.10g',steps,s.warmBestStep,...
                    s.warmFval(1),s.warmTime,s.time,cpu);
            end
            fprintf(fid,'\n');
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
        end
    end
end
end
