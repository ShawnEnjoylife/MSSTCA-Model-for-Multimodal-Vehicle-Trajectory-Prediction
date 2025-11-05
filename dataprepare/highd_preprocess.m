%% Process HighD dataset
% This is required before training the models in our work:
clear
clc


%% Inputs:
% Location of raw input files:
n_subsets = 60;
highd_forward_dir = './dataset/raw_dataset/highd';  
forward_files = cell(1, n_subsets); 
for i = 1:n_subsets
    filename = sprintf('%02d-forward.csv', i);  
    forward_files{i} = fullfile(highd_forward_dir, filename);
end

%% Load data and add dataset ids
traj = cell(1, n_subsets); 
for i = 1:n_subsets
    data = readmatrix(forward_files{i}, 'HeaderLines', 1);
    traj{i} = single([i * ones(size(data, 1), 1), data]);
end

%
for k = 1:n_subsets

    traj{k} = traj{k}(:,[1,3,2,5,4,8,10,26,28]);
    % (1)dsid (2)vehid (3)frame id (4)x (5)y
    % (6)velocity (7) acceleration (8)lane id
    % (9)class

    % initialization
    vehTrajs{k} = containers.Map;
    vehTimes{k} = containers.Map;
   
end

%%  add maneuver and surrounding vehicles information
%% Parse fields (listed above):
disp('Parsing fields...')

for ii = 1:n_subsets
    vehIds = unique(traj{ii}(:,2));

    for v = 1:length(vehIds)
        vehTrajs{ii}(int2str(vehIds(v))) = traj{ii}(traj{ii}(:,2) == vehIds(v),:);
    end
    
    timeFrames = unique(traj{ii}(:,3));

    for v = 1:length(timeFrames)
        vehTimes{ii}(int2str(timeFrames(v))) = traj{ii}(traj{ii}(:,3) == timeFrames(v),:);
    end
    
    for k = 1:length(traj{ii}(:,1))        
        time = traj{ii}(k,3);
        dsId = traj{ii}(k,1);
        vehId = traj{ii}(k,2);
        vehtraj = vehTrajs{ii}(int2str(vehId));
        ind = find(vehtraj(:,3)==time);
        ind = ind(1);
        lane = traj{ii}(k,8);
        
        
       %% Get lateral maneuver:
        ub = min(size(vehtraj,1),ind+40);
        lb = max(1, ind-40);
        if vehtraj(ub,8)>vehtraj(ind,8) || vehtraj(ind,8)>vehtraj(lb,8)
            traj{ii}(k,10) = 3;
        elseif vehtraj(ub,8)<vehtraj(ind,8) || vehtraj(ind,8)<vehtraj(lb,8)
            traj{ii}(k,10) = 2;
        else
            traj{ii}(k,10) = 1;
        end
        
        
       %% Get longitudinal maneuver:
        ub = min(size(vehtraj,1),ind+50);
        lb = max(1, ind-40);
        if ub==ind || lb ==ind
            traj{ii}(k,11) =1;
        else
            vHist = (vehtraj(ind,5)-vehtraj(lb,5))/(ind-lb);
            vFut = (vehtraj(ub,5)-vehtraj(ind,5))/(ub-ind);
            if vFut/vHist <0.8
                traj{ii}(k,11) =2;
            elseif vFut/vHist > 1.25
                traj{ii}(k,11) = 3;
            else
                traj{ii}(k,11) =1;
            end
        end
        % Get 
        % Get grid locations:
        t = vehTimes{ii}(int2str(time));
        frameEgo = t(t(:,8) == lane,:);
        frameL = t(t(:,8) == lane-1,:);
        frameR = t(t(:,8) == lane+1,:);
        if ~isempty(frameL)
            for l = 1:size(frameL,1)
                y = frameL(l,5)-traj{ii}(k,5);
                if abs(y) <90
                    gridInd = 1+round((y+90)/15);
                    traj{ii}(k,11+gridInd) = frameL(l,2);
                end
            end
        end
        for l = 1:size(frameEgo,1)
            y = frameEgo(l,5)-traj{ii}(k,5);
            if abs(y) <90 && y~=0
                gridInd = 14+round((y+90)/15);
                traj{ii}(k,11+gridInd) = frameEgo(l,2);
            end
        end
        if ~isempty(frameR)
            for l = 1:size(frameR,1)
                y = frameR(l,5)-traj{ii}(k,5);
                if abs(y) <90
                    gridInd = 27+round((y+90)/15);
                    traj{ii}(k,11+gridInd) = frameR(l,2);
                end
            end
        end
        
    end
end

save('allData_s','traj');


%% Split train, validation, test
load('./allData_s','traj');
disp('Splitting into train, validation and test sets...')

tracks = {};
trajAll = [];
for k = 1:n_subsets
    vehIds = unique(traj{k}(:, 2));
    for l = 1:length(vehIds)
        vehTrack = traj{k}(traj{k}(:, 2)==vehIds(l), :);
        tracks{k,vehIds(l)} = vehTrack(:, 3:11)'; % features and maneuver class id
        filtered = vehTrack(30+1:end-50, :);
        trajAll = [trajAll; filtered];
    end
end
clear traj;

trajTr=[];
trajVal=[];
trajTs=[];
for ii = 1:n_subsets
    no = trajAll(find(trajAll(:,1)==ii),:);
    len1 = length(no)*0.7;
    len2 = length(no)*0.8;
    trajTr = [trajTr;no(1:len1,:)];
    trajVal = [trajVal;no(len1:len2,:)];
    trajTs = [trajTs;no(len2:end,:)];
end

disp('Saving mat files...')
%%
traj = trajTr;
save('TrainSet','traj','tracks');

traj = trajVal;
save('ValSet','traj','tracks');

traj = trajTs;
save('TestSet','traj','tracks');










