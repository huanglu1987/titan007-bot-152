// Optimize disjoint slips obtained by recursively splitting one match's ranked outcomes.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <unordered_map>
#include <vector>
#include <iomanip>
using namespace std;
constexpr int cap=75;
using V=array<double,cap+1>;
int n;
double q[14][3];
vector<int> pivots, costs[6];
unordered_map<unsigned,V> memo[6];
// 0: free, 1: fixed (probability paid by the parent), 2: top pair, 3: bottom pair
int kind(unsigned mask,int j){return (mask>>(j*2))&3;}
unsigned change(unsigned mask,int j,int val){return (mask&~(3u<<(j*2)))|(val<<(j*2));}
struct Split {int j,left,right;double a,b;int ra,rb;};
template<class F> void each(unsigned mask,F f){
 for(int j:pivots){
  int s=kind(mask,j);
  if(s==0){
   f(Split{j,1,3,q[j][0],1,0,-1});
   f(Split{j,2,1,1,q[j][2],-1,2});
  }else if(s>=2){
   int r=s-2; f(Split{j,1,1,q[j][r],q[j][r+1],r,r+1});
  }
 }
}
// For one slip, keep the best mass at each product of widths (1, 2 or 3).
V one(unsigned mask,int target=0){
 V v{};v[1]=1;
 int trace[14][cap+1]={};
 for(int j=0;j<n;j++){
  int s=kind(mask,j);
  if(s==1)continue;
  int lo=(s==3);
  for(int c:costs[1]){
   double best=v[c]*q[j][lo];int width=1;
   if(c%2==0){
    double m=v[c/2]*(q[j][lo]+q[j][lo+1]);
    if(m>best){best=m;width=2;}
   }
   if(!s && c%3==0){
    double m=v[c/3]*(q[j][0]+q[j][1]+q[j][2]);
    if(m>best){best=m;width=3;}
   }
   v[c]=best;
   if(target)trace[j][c]=width;
  }
 }
 if(target){
  cout<<" ";
  for(int j=n-1;j>=0;j--){
   int s=kind(mask,j);
   int w=s==1?1:trace[j][target];assert(w>0);
   cout<<w;target/=w;
  }
  assert(target==1);
 }
 return v;
}
// Combine disjoint branches. The memo key excludes probabilities already paid.
const V& solve(unsigned m,int k){
 auto [it,added]=memo[k].try_emplace(m,V{});
 V& z=it->second;
 if(!added)return z;
 if(k==1){z=one(m);return z;}
 each(m,[&](Split s){
  for(int a=1;a<k;a++){
   int b=k-a;
   auto &u=solve(change(m,s.j,s.left),a);
   auto &v=solve(change(m,s.j,s.right),b);
   for(int x:costs[a]){
    if(x<2||!u[x])continue;
    double d=s.a*u[x];
    for(int y:costs[b])if(y>=2&&x+y<=cap&&v[y]){
     z[x+y]=max(z[x+y],d+s.b*v[y]);
    }
   }
  }
 });
 return z;
}
// Emit branch offsets in fixture order and widths in reverse DP traceback order.
void emit(unsigned m,int k,int c,array<int,14> fixed){
 if(k==1){
  cout<<" "<<c<<" ";
  for(int j=0;j<n;j++)cout<<(kind(m,j)==1?fixed[j]:(kind(m,j)==3));
  one(m,c);return;
 }
 double goal=solve(m,k)[c];bool found=false;
 each(m,[&](Split s){
  if(found)return;
  for(int a=1;a<k;a++){
   auto l=change(m,s.j,s.left),r=change(m,s.j,s.right);
   auto &u=solve(l,a);auto &v=solve(r,k-a);
   for(int x:costs[a]){
    int y=c-x;
    if(x<2||y<2||!u[x]||!v[y])continue;
    if(abs(s.a*u[x]+s.b*v[y]-goal)<goal*1e-12){
     found=true;
     fixed[s.j]=s.ra;emit(l,a,x,fixed);
     fixed[s.j]=s.rb;emit(r,k-a,y,fixed);return;
    }
   }
  }
 });
 assert(found);
}
int main(){
 for(int x=cap;x>=1;x--){int t=x;while(t%2==0)t/=2;while(t%3==0)t/=3;if(t==1)costs[1].push_back(x);}
 for(int k=2;k<=5;k++)for(int x=2*k;x<=cap;x++)costs[k].push_back(x);
 while(cin>>n){
  assert(n==9||n==14);
  pivots.clear();
  for(int j=0;j<n;j++){for(double &p:q[j])cin>>p;pivots.push_back(j);}
  stable_sort(pivots.begin(),pivots.end(),[](int i,int j){return q[i][1]/q[i][0]>q[j][1]/q[j][0];});
  for(auto& m:memo)m.clear();
  double best=solve(0,5)[cap];assert(best>0);
  cout<<setprecision(17)<<best;emit(0,5,cap,{});cout<<endl;
 }
}
