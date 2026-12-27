function mmtpl_half_run(work,out,validationOnly,start,adaptive)
% Small-sample comparison of p=1 and p=1/2 using the MATLAB solver.
% Run bench/mmtpl_half.py to acquire the source arrays and fixed row orders.
% All targets share an input design, so only one neighborhood search is needed.
if nargin<4, start=0; end
if nargin<5, adaptive=false; end
root=fileparts(fileparts(mfilename('fullpath')));
old=path; restore=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'MTPL'),fullfile(root,'MMTPL'),fullfile(root,'bench'));
fd=fopen(out,'w'); assert(fd>=0); guard=onCleanup(@()fclose(fd)); %#ok<NASGU>
header=['dataset,seed,ntrain,nval,ntest,p,trial,lambdaA,lambdaGraph,lambdaB,' ...
    'ridge,residual,val_rmse,test_rmse,iterations,initial,final,fit_s'];
if adaptive
    header=[header ',profile,validation_1,validation_2,validation_3'];
end
fprintf(fd,'%s\n',header);
names={'SARCOS','RF1'};
for i=1:2
    name=names{i};
    D=load(fullfile(work,[name '.mat']));
    for rep=1:size(D.order,1)
        for n=double(D.sizes(:)')
            train=D.order(rep,401:400+n);
            val=D.order(rep,201:400);
            test=D.order(rep,1:200);
            x=D.features(train,:);
            mu=mean(x,1); sd=std(x,0,1); sd(sd<1e-10)=1;
            scale=@(z)[(z-mu)./sd,ones(size(z,1),1)]';
            U=scale(x); V=scale(D.features(val,:));
            T=size(D.targets,2);
            X=repmat({U},1,T); Q=repmat({V},1,T);
            Y=num2cell(D.targets(train,:)',2);
            [~,G,R]=network_graph({U},{V},5,.01);
            S=kron(speye(T),G);
            globals=1:n+1:T*(n+1);
            S(globals,globals)=ones(T)-eye(T);
            edges=nnz(S);
            reg=[.25 1/64 1/256 .25 .9; 1 1/4 1/16 4 .1];
            offset=zeros(1,T);
            if adaptive
                offset=mean(D.targets(train,:),1);
                y=D.targets(train,:)-offset;
                Y=num2cell(y',2);
                % Columns: A penalty, p=1 graph penalty, B penalty, ridge, residual.
                % Zero in the ridge column requests leave-one-out calibration.
                reg=[.25 1/16 1/64 0 .85; .25 1/4 1/64 0 .2; 1 1 1/16 0 .05];
                warm=mmtpl_half_warm(U,y,S,reg);
            end
            for p=[1 .5]
                % Keep the regularizer on a comparable scale as p changes:
                % ||v||_p / E^(1/p-1) corresponds to E times the power mean.
                % Pass the adjusted weight to Eq. (12) without modifying it.
                best=Inf; valScores=zeros(1,size(reg,1));
                for k=1:size(reg,1)
                    row=reg(k,:); row(2)=row(2)/edges^(1/p-1);
                    opts=struct('p',p,'nIterIn',4,'nIterOut',5,'nIterGraph',1,...
                        'absTol',1e-3,'init',2,'ridge',row(4),'residual',row(5),'smooth',.1);
                    if adaptive
                        opts.initialA=warm(k).A; opts.initialB=warm(k).B;
                        opts.smooth=warm(k).smooth;
                        opts.ridge=1; % Unused when both factors are supplied.
                        if p==.5, row(2)=reg(k,2)*warm(k).ratio; end
                    end
                    [theta,stats]=Least_MMTPL(X,Y,S,row(1),row(2),row(3),opts);
                    assert(all(isfinite(stats.Fval)) && all(diff(stats.Fval)<=1e-7));
                    rv=evaluate(Q,theta,R{1},D.targets(val,:)-offset); valScores(k)=rv;
                    if validationOnly
                        fprintf('%s %d p=%g k=%d val=%.4f fit=%.3fs\n',name,n,p,k,rv,stats.time);
                    end
                    if rv<best
                        best=rv; chosen=k; fit=theta; s=stats; hyper=row;
                    end
                end
                rt=NaN;
                if ~validationOnly
                    if p==1
                        W=scale(D.features(test,:));
                        [~,~,Rtest]=network_graph({U},{W},5,.01);
                    end
                    rt=evaluate(repmat({W},1,T),fit,Rtest{1},D.targets(test,:)-offset);
                end
                fprintf(fd,'%s,%d,%d,200,200,%g,%d',name,9499+start+rep,n,p,chosen);
                fprintf(fd,',%.15g',hyper,best,rt,s.nIter,s.Fval(1),s.Fval(end),s.time);
                if adaptive, fprintf(fd,',adaptive,%.15g,%.15g,%.15g',valScores); end
                fprintf(fd,'\n');
                fprintf('%s seed %d n=%d p=%g val=%.4f test=%.4f\n',name,9499+start+rep,n,p,best,rt);
                if exist('OCTAVE_VERSION','builtin'), fflush(fd); fflush(stdout); end
            end
        end
    end
end
end

function value=evaluate(X,theta,R,Y)
pred=network_predict(X,theta,repmat({R},1,numel(X)));
value=network_metrics(num2cell(Y',2),pred);
end
