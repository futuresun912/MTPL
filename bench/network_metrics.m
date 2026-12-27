function [rmse,nmse,mae,perTask]=network_metrics(y,pred)
%NETWORK_METRICS Match the released evalMTPL implementation, not its header.
% Sample-weighted mean over task RMSE, MSE/sample variance, MAE.
% A constant test task makes its NMSE and the aggregate NMSE undefined.
T=numel(y); assert(iscell(y) && iscell(pred) && numel(pred)==T && T>0);
perTask=zeros(T,3); n=zeros(T,1);
for t=1:T
    a=double(y{t}(:)); b=double(pred{t}(:)); n(t)=numel(a);
    assert(numel(b)==n(t) && n(t)>0 && all(isfinite(a)) && all(isfinite(b)));
    mse=mean((a-b).^2); v=var(a,0);
    ratio=NaN;
    if v>0, ratio=mse/v; end
    perTask(t,:)=[sqrt(mse),ratio,mean(abs(a-b))];
end
m=(n'/sum(n))*perTask;
rmse=m(1); nmse=m(2); mae=m(3);
end
