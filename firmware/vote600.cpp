#include <Arduino.h>
#include <algorithm>
#include <cmath>
#include "../model_exports/vote600.hpp"

asm(".pushsection .rodata\n.balign 4\n.global forest600\nforest600:\n"
    ".incbin \"model_exports/vote600.bin\"\n.popsection\n");
struct Node {
    float threshold;
    uint16_t right;
    uint8_t feature;
    uint8_t label;
};
static_assert(sizeof(Node)==8);
extern "C" const Node forest600[];

namespace {
using namespace frozen;
constexpr int length = 1110;
struct Input {
    uint16_t raw[length];
    int shift;
    float offset;
};
struct Timing {
    uint32_t filter, features, forest, head, spectral, total;
};
struct Complex { float re, im; };
Complex spectrum[1000];
float filtered[200], features[15][7];

void addSoftmax(float* logits, float* scores, float weight) {
    const float peak = *std::max_element(logits,logits+5);
    float sum = 0;
    for (int i=0; i<5; ++i) {
        logits[i] = expf(logits[i]-peak);
        sum += logits[i];
    }
    for (int i=0; i<5; ++i) scores[i] += weight*logits[i]/sum;
}

// Mixed radix 2/5 preserves the original 1000-point bin spacing.
void fft(Complex* out, const Input& input, int index, int stride, int size) {
    if (size==1) {
        out[0] = {std::max(0.f, input.raw[index+55]-input.offset),0};
        return;
    }
    int radix = size%2==0 ? 2 : 5;
    int part = size/radix;
    for (int j=0;j<radix;++j)
        fft(out+j*part,input,index+j*stride,stride*radix,part);
    for (int k=0;k<part;++k) {
        Complex tmp[5] = {};
        for (int j=0;j<radix;++j) {
            Complex v = out[k+j*part];
            for (int p=0;p<radix;++p) {
                int angle = ((k+p*part)*stride*j)%1000;
                tmp[p].re += v.re*cosine[angle]-v.im*sine[angle];
                tmp[p].im += v.re*sine[angle]+v.im*cosine[angle];
            }
        }
        for (int p=0;p<radix;++p) out[k+p*part] = tmp[p];
    }
}

void spectralVote(const Input& input,float* scores) {
    fft(spectrum,input,0,1,1000);
    float logits[5];
    std::copy(ldaBias,ldaBias+5,logits);
    for (int b=0;b<10;++b) {
        float power=0;
        for (int k=1;k<=50;++k) {
            Complex v=spectrum[b*50+k];
            power += v.re*v.re+v.im*v.im;
        }
        float z=(log1pf(power/50)-bandMu[b])/bandSigma[b];
        for (int c=0;c<5;++c) logits[c]+=z*lda[c][b];
    }
    addSoftmax(logits,scores,1);
}

void describe(const float* x,float* f) {
    float sorted[60], sum=0, squares=0, early=0, diff=0;
    for (int i=0;i<60;++i) {
        sorted[i]=x[i];
        sum+=x[i];
        squares+=x[i]*x[i];
        if (i<30) early+=x[i];
        if (i) diff+=fabsf(x[i]-x[i-1]);
    }
    std::sort(sorted,sorted+60);
    f[0]=sum/60;
    f[1]=sqrtf(squares/60);
    float variance=0;
    for (float v:sorted) variance+=(v-f[0])*(v-f[0]);
    f[2]=sqrtf(variance/60);
    f[3]=.9f*sorted[53]+.1f*sorted[54];
    f[4]=sorted[59];
    f[5]=diff*100/59;
    f[6]=(sum-2*early)/9;
    for (int i=0;i<7;++i) f[i]=(f[i]-mu[i])/sigma[i];
}

void neuralVote(const float* x,float* scores) {
    float logits[5];
    std::copy(headBias,headBias+5,logits);
    for (int j=0;j<16;++j) {
        float h=bias[j];
        for (int i=0;i<7;++i) h+=first[i][j]*x[i];
        for (int c=0;c<5;++c) logits[c]+=head[c][j]*std::max(0.f,h);
    }
    addSoftmax(logits,scores,1.f/15);
}

int predict(const Input& input,Timing& timing) {
    uint32_t start=micros();
    for (int i=0;i<200;++i) {
        float value=0;
        for (int j=0;j<101;++j)
            value+=(input.raw[input.shift+5*i+j]-input.offset)*fir[j];
        filtered[i]=value;
    }
    uint32_t a=micros();
    for (int i=0;i<15;++i) describe(filtered+10*i,features[i]);
    uint32_t b=micros();
    float scores[5]={};
    for (uint32_t root:roots) {
        for (const auto& x:features) {
            const Node* node=forest600+root;
            while (node->feature!=255)
                node += x[node->feature]<=node->threshold ? 1 : node->right;
            scores[node->label]+=1.f/1800;
        }
    }
    uint32_t c=micros();
    for (const auto& x:features) neuralVote(x,scores);
    uint32_t d=micros();
    spectralVote(input,scores);
    int best=std::max_element(scores,scores+5)-scores;
    uint32_t end=micros();
    timing={a-start,b-a,c-b,d-c,end-d,end-start};
    return best;
}

struct Frame {
    Input input;
    uint32_t stamp, gaps;
};
QueueHandle_t pending;
TaskHandle_t sampler;
Frame frame;
uint8_t packet[2225];

void capture(void*) {
    static Frame rolling;
    static uint16_t idle[500];
    for (;;) {
        ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
        uint32_t tick=micros();
        int count=0, idleCount=0;
        rolling.gaps=0;
        rolling.input.shift=5;
        while (!ulTaskNotifyTake(pdTRUE,0)) {
            if (int32_t(micros()-tick)<0) {
                vTaskDelay(1);
                continue;
            }
            uint32_t now=micros();
            if (now-tick>=2000) {
                rolling.gaps+=(now-tick)/2000;
                tick=now;
                count=0;
            }
            tick+=2000;
            uint16_t value=analogRead(6);
            if (idleCount<500) {
                idle[idleCount++]=value;
                if (idleCount==500) {
                    std::sort(idle,idle+500);
                    rolling.input.offset=(idle[249]+idle[250])*.5f;
                }
                continue;
            }
            rolling.input.raw[count++]=value;
            if (count==length) {
                rolling.stamp=now;
                xQueueOverwrite(pending,&rolling);
                memmove(rolling.input.raw,rolling.input.raw+50,(length-50)*sizeof(uint16_t));
                count-=50;
            }
        }
    }
}
bool benchmarking=false;

void replay() {
    for (size_t pos=0;pos<sizeof(packet);pos+=128) {
        size_t bytes=std::min(size_t(128),sizeof(packet)-pos);
        if (Serial.readBytes((char*)packet+pos,bytes)!=bytes) {
            Serial.println("ERROR");
            return;
        }
        Serial.write('+');
    }
    memcpy(&frame.input.offset,packet,4);
    frame.input.shift=packet[4];
    if (frame.input.shift>9) { Serial.println("ERROR"); return; }
    memcpy(frame.input.raw,packet+5,sizeof(frame.input.raw));
    Timing t;
    int label=predict(frame.input,t);
    Serial.printf("RESULT,%d,%u,%u,%u,%u,%u,%u\n",label,t.filter,t.features,t.forest,t.head,t.spectral,t.total);
}
} // namespace

void setup() {
    Serial.begin(460800);
    analogReadResolution(12);
    analogSetPinAttenuation(6,ADC_11db);
    pending=xQueueCreate(1,sizeof(Frame));
    xTaskCreatePinnedToCore(capture,"gpio6",4096,nullptr,3,&sampler,0);
    xTaskNotifyGive(sampler);
}

void loop() {
    if (Serial.available()) {
        int cmd=Serial.read();
        if (cmd=='B') {
            if (!benchmarking) xTaskNotifyGive(sampler);
            benchmarking=true;
            Serial.printf("V600,%u,%u\n",ESP.getFreeHeap(),ESP.getSketchSize());
        } else if (cmd=='W' && benchmarking) {
            replay();
        } else if (cmd=='L' && benchmarking) {
            xQueueReset(pending);
            benchmarking=false;
            xTaskNotifyGive(sampler);
        }
    }
    if (!benchmarking && xQueueReceive(pending,&frame,0)==pdTRUE) {
        Timing t;
        int label=predict(frame.input,t);
        if (Serial) Serial.printf("PRED,%u,%s,%u,%u\n",frame.stamp,frozen::labels[label],frame.gaps,t.total);
    }
    delay(1);
}
