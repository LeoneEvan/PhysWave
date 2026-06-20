clf;
clc;
close all;
clear all;
%% parameter settings
% path setting
PATH='C:\Users\wwqua\workspace\CMAF_Source\Annotated DIDSON fishery dataset (1)\Annotated DIDSON fishery dataset';   %modify your path here !
%channel parameter
SP.numPaths = 1;
SP.propSpeed = 1520;
SP.channelDepth = 30;
SP.fc=100e3;
SP.VoltageResponse=80;
SP.initial_position=[4.7083; 0; -15];
SP.velocity=[0; 0; 0];
SP.voltage_sensitivity=-140;
SP.maxRange = 15;                           % Maximum unambiguous range
SP.rangeRes = 0.1;                          % Required range resolution
SP.prf = SP.propSpeed/(2*SP.maxRange);            % Pulse repetition frequency
SP.pulse_width = 2*SP.rangeRes/SP.propSpeed;      % Pulse width
SP.pulse_bw = 1/SP.pulse_width;                % Pulse bandwidth
SP.fs = 2*SP.pulse_bw;                         % Sampling rate
SP.gain=40;
SP.noisefigure=10;
SP.seed=2007;
% data size (ds) struct will be created dynamically after reading files

%% read data
disp('Reading data files...');
filename1=strcat(PATH,'\DIDSON_dataset\smbass_result_1fish.csv');
filename2=strcat(PATH,'\DIDSON_dataset\carp_result_1fish.csv');
filename3=strcat(PATH,'\DIDSON_dataset\walleye_result_1fish.csv');
filename4=strcat(PATH,'\DIDSON_dataset\sucker_result_1fish.csv');
filename5=strcat(PATH,'\DIDSON_dataset\lamprey_result_1fish.csv');
filename6=strcat(PATH,'\didson_custom_extra\pike_result_1fish.csv');
filename7=strcat(PATH,'\didson_custom_extra\lmbass_result_1fish.csv');

smbass_data=readtable(filename1);
ds.smbass = height(smbass_data);

carp_data=readtable(filename2);
ds.carp = height(carp_data);

walleye_data=readtable(filename3);
ds.walleye = height(walleye_data);

sucker_data=readtable(filename4);
ds.sucker = height(sucker_data);

lamprey_data=readtable(filename5);
ds.lamprey = height(lamprey_data);

pike_data=readtable(filename6);
ds.pike = height(pike_data);

lmbass_data=readtable(filename7);
ds.lmbass = height(lmbass_data);

disp('Data reading complete.');

%% emulation & output file
disp('Starting emulation...');

% --- smbass ---
if ds.smbass > 0
    smbass_input=table2array(smbass_data(:,2:6));
    smbass_output=sonar_emulator(smbass_data, smbass_input, ds.smbass, SP);
    disp('Finish smbass emulation!');
    writetable(smbass_output,strcat(PATH,'\smbass_output_1fish.csv'));
else
    disp('Skipping smbass (file is empty).');
end

% --- carp ---
if ds.carp > 0
    carp_input=table2array(carp_data(:,2:6));
    carp_output=sonar_emulator(carp_data, carp_input, ds.carp, SP);
    disp('Finish carp emulation!');
    writetable(carp_output,strcat(PATH,'\carp_output_1fish.csv'));
else
    disp('Skipping carp (file is empty).');
end

% --- walleye ---
if ds.walleye > 0
    walleye_input=table2array(walleye_data(:,2:6));
    walleye_output=sonar_emulator(walleye_data, walleye_input, ds.walleye, SP);
    disp('Finish walleye emulation!');
    writetable(walleye_output,strcat(PATH,'\walleye_output_1fish.csv'));
else
    disp('Skipping walleye (file is empty).');
end

% --- sucker ---
if ds.sucker > 0
    sucker_input=table2array(sucker_data(:,2:6));
    sucker_output=sonar_emulator(sucker_data, sucker_input, ds.sucker, SP);
    disp('Finish sucker emulation!');
    writetable(sucker_output,strcat(PATH,'\sucker_output_1fish.csv'));
else
    disp('Skipping sucker (file is empty).');
end

% --- lamprey ---
if ds.lamprey > 0
    lamprey_input=table2array(lamprey_data(:,2:6));
    lamprey_output=sonar_emulator(lamprey_data, lamprey_input, ds.lamprey, SP);
    disp('Finish lamprey emulation!');
    writetable(lamprey_output,strcat(PATH,'\lamprey_output_1fish.csv'));
else
    disp('Skipping lamprey (file is empty).');
end

% --- pike ---
if ds.pike > 0
    pike_input=table2array(pike_data(:,1:5)); % <-- 修复：使用 1:5
    pike_output=sonar_emulator(pike_data, pike_input, ds.pike, SP);
    disp('Finish pike emulation!');
    writetable(pike_output,strcat(PATH,'\pike_output_1fish.csv'));
else
    disp('Skipping pike (file is empty).');
end

% --- lmbass ---
if ds.lmbass > 0
    lmbass_input=table2array(lmbass_data(:,1:5)); % <-- 修复：使用 1:5
    lmbass_output=sonar_emulator(lmbass_data, lmbass_input, ds.lmbass, SP);
    disp('Finish lmbass emulation!');
    writetable(lmbass_output,strcat(PATH,'\lmbass_output_1fish.csv'));
else
    disp('Skipping lmbass (file is empty).');
end

disp('All processing finished.');