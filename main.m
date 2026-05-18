clc;clear
rand('seed',100);
addpath('ClusteringMeasure')
addpath('dataset')
addpath('twist')
addpath('funs')

dataset='UCI_3view.mat';
load(dataset);
Y=truth;
X1=data{1};
X2=data{2};
X3=data{3};
numClust=length(unique(Y));
num_views=3;
data{1}=double(X1);
data{2}=double(X2);
data{3}=double(X3);

tr_num=size(X1,1);
X1=data{1};
X2=data{2};
X3=data{3};

for v=1:3
    X{v}=data{v};
    [X{v}]=NormalizeData(X{v});
end
 
ratio=1;
sigma(1)=ratio*optSigma(X1);
sigma(2)=ratio*optSigma(X2);
sigma(3)=ratio*optSigma(X3);
gt=Y;
cls_num = numClust;

K=[];
T=cell(1,num_views);
for j=1:num_views
    options.KernelType = 'Gaussian';
    options.t = sigma(j);
    K(:,:,j) = constructKernel(data{j},data{j},options);
    T{j}=K(:,:,j);
end
T_tensor = cat(3, T{:,:});
t = T_tensor(:);
V = length(data); N = size(data{1},1); 

all_dim=0;
for k=1:V
    all_dim=all_dim+size(X{k},2);
    Z{k} = zeros(N,N); 
    J{k} = zeros(N,N);
    C{k} = zeros(N,N);
end
Z_tensor = cat(3, Z{:,:});
J_tensor = cat(3, J{:,:}); 
C_tensor = cat(3, C{:,:});  
S_tensor=T_tensor;
sX = [N, N, V]; 

H = eye(tr_num)-1/tr_num*ones(tr_num);
for ii=1:3
    dim=size(X{ii},2);
    invXTX{ii}=inv(10^(-6)*eye(dim,dim)+X{ii}'*H*X{ii});
end

iter = 0;
tol = 1e-6;
max_iter=75;
d=6;               
alpha=100;                   
gamma=40;           
beta=0.1;          
p_s=0.9;             
omega=[0.5 1 10]';

rho=1e-4;
eta=2;
rho_max=1e12;
W_cat_matrix=zeros(all_dim,d);


while iter < max_iter
    fprintf('----processing iter %d--------\n', iter+1);
    Zpre=Z_tensor;
    Wpre=W_cat_matrix;

    % Update Z 
    for ii=1:num_views
        S_v = S_tensor(:,:,ii); 
        J_v = J_tensor(:,:,ii); 
        C_v = C_tensor(:,:,ii); 
        T_v = (alpha*S_v + rho*J_v - C_v)./(alpha + rho);
        lambda_l12 = 2*beta / (alpha + rho);
        Z{ii} = solve_L12norm(T_v, lambda_l12);
    end
    Z_tensor = cat(3, Z{:,:});


    % Update J
    z = Z_tensor(:);
    c = C_tensor(:);
    [j, objV] = wshrinkObj_weight_lp( z + 1/rho*c , omega./rho ,sX, 0 ,3 ,p_s); 
    J_tensor = reshape(j, sX); 
    for ii=1:V
        J{ii}=J_tensor(:,:,ii);
    end
    
     % Update W
    for ii=1:num_views
        tmp_S=S_tensor(:,:,ii);
        tmp_D=diag(sum(tmp_S));
        tmp_L=tmp_D-tmp_S;
        M = invXTX{ii}*(X{ii}'*tmp_L*X{ii});
        [tmp_W,~] = eigs(M, d);
        W{ii} =tmp_W*diag(1./sqrt(diag(tmp_W'*tmp_W)));
    end
    W_cat_matrix = [W{1};W{2};W{3}];
   
    % Update S
    for ii=1:num_views
        A=zeros(N);
        distx = L2_distance_1(W{ii}'*X{ii}',W{ii}'*X{ii}');
        [temp, idx] = sort(distx,2);
        tmp_Z=Z{ii};
        for jj=1:N
            dxi = distx(jj,:);
            ad = -(dxi-alpha*tmp_Z(jj,:))/(alpha+gamma);
            A(jj,:) = EProjSimplex_new(ad);
        end
        S_tensor(:,:,ii)=A;
    end

    % Update y(C)
    C_tensor = C_tensor + rho * (Z_tensor - J_tensor);
   
    % Update rho
    rho = min(eta * rho, rho_max);

    err = norm(J_tensor(:) - Z_tensor(:), inf);
    if err < tol
        break;
    end
    iter = iter+1;
end

S = zeros(N,N);
for k=1:num_views
    S = S + Z{k};
end
S=(S+S')/2;
C = SpectralClustering(S,cls_num);

[A,nmi,avgent] = compute_nmi(gt,C);
ACC = Accuracy(C,double(gt));
[AR,RI,MI,HI]=RandIndex(gt,C);

fprintf('nmi=%.6f, AR=%.6f, ACC=%.6f\n',...
    nmi(1), AR(1), ACC(1));